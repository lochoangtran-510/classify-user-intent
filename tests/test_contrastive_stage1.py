import ast
import copy
import importlib.util
import json
import shutil

import pytest

from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.contrastive_objective import paired_epoch_order
from intent_mlops.retraining.intent_exclusion import expand_payload, row_id, validate_episode
from pipelines import run_contrastive_stage1 as pipeline


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    if not (pipeline.PARENT / "lock.json").is_file():
        pytest.skip("Requires local frozen intent-exclusion experiment; no weights are downloaded in CI")
    destination = tmp_path_factory.mktemp("paired-stage1") / "experiment"
    plan = pipeline.prepare(destination, owner="test-owner", slug="test-paired-stage1")
    return destination, plan


def load_worker(path):
    spec = importlib.util.spec_from_file_location("paired_stage1_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assignment(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"Missing assignment: {name}")


def test_real_payload_preserves_cold_corpora_and_excludes_evaluation_targets(prepared):
    destination, plan = prepared
    assert pipeline.verify_lock(destination)[0] == plan
    shared = json.loads((destination / "payload.json").read_text())
    original = json.loads((pipeline.PARENT / "payload.json").read_text())
    assert shared["corpora"] == original["corpora"]
    assert shared["evaluation"] == original["evaluation"]
    assert shared["labels"] == original["labels"]
    assert [episode["name"] for episode in shared["episodes"]] == plan["episodes"]
    assert "full_control" not in plan["episodes"]
    assert len(plan["episodes"]) == 5
    assert all(set(row) == {"source_sample_id", "text"} for row in shared["evaluation"])
    assert "original_label" not in (destination / "payload.json").read_text()
    assert "calibration_ids" not in shared
    evaluation_ids = {row_id(row) for row in shared["evaluation"]}
    expanded = expand_payload(shared)
    old = {episode["name"]: episode for episode in expand_payload(original)["episodes"]}
    for episode in expanded["episodes"]:
        name = episode["name"]
        assert episode == old[name]
        assert validate_episode(episode, expanded["evaluation"]) == plan["episode_counts"][name]
        for corpus in ["stage0", "stage1", "prototype"]:
            assert not {row_id(row) for row in episode[corpus]} & evaluation_ids
            assert not {row["label"] for row in episode[corpus]} & set(episode["hidden_intents"])
        assert all(row["label"] != "oos" for row in episode["prototype"])


def test_real_sampler_preserves_exposure_and_has_distinct_known_positives(prepared):
    destination, plan = prepared
    episodes = expand_payload(json.loads((destination / "payload.json").read_text()))["episodes"]
    batch_size = plan["training"]["per_device_batch_size"]
    for episode in episodes:
        ids = [row_id(row) for row in episode["stage1"]]
        labels = [row["label"] for row in episode["stage1"]]
        for epoch, expected_hash in enumerate(plan["sampler_epoch_sha256"][episode["name"]]):
            order = paired_epoch_order(labels, plan["seed"], epoch)
            assert sorted(order) == list(range(len(ids)))
            assert len({ids[i] for i in order}) == len(ids)
            assert (
                pipeline.hashlib.sha256(json.dumps([ids[i] for i in order]).encode()).hexdigest()
                == expected_hash
            )
            paired_known = known = 0
            for offset in range(0, len(order), batch_size):
                batch_labels = [labels[i] for i in order[offset : offset + batch_size]]
                known_labels = [label for label in batch_labels if label != "oos"]
                known += len(known_labels)
                paired_known += sum(known_labels.count(label) > 1 for label in known_labels)
            # This verifies useful distinct-utterance positives in the actual
            # locked corpus, beyond same-row dropout views alone.
            assert paired_known / known > 0.99


def test_rendered_worker_uses_identical_prompts_and_only_verified_cold_v0(prepared):
    destination, plan = prepared
    path = destination / "job/run.py"
    worker = load_worker(path)
    shared = json.loads((destination / "payload.json").read_text())
    assert worker.payload() == expand_payload(shared)
    assert worker.SYSTEMS == assignment(
        (pipeline.ROOT / "kaggle/intent_exclusion/run.py").read_text(), "SYSTEMS"
    )
    assert worker.CONFIG["arms"] == ["masked_ce", "masked_ce_supcon"]
    assert worker.CONFIG["contrastive"] == plan["config"]["contrastive"]
    assert worker.CONFIG["model"] == plan["model"]
    assert worker.CONFIG["training"]["gradient_scaler_init_scale"] == 1024
    assert "calibration_ids" not in worker.CONFIG
    assert "old_labels" not in worker.CONFIG
    assert path.stat().st_size < 1_000_000
    for files in worker.CONFIG["parent_files"].values():
        assert all(relative.startswith("stage0/") for relative in files)
        assert "stage0/adapter_model.safetensors" in files
        assert "stage0/training_manifest.json" in files
        assert "stage0/tokenizer.json" in files
        assert "stage0/training_args.bin" not in files
        assert "stage0/README.md" not in files
    metadata = json.loads((destination / "job/kernel-metadata.json").read_text())
    assert metadata["id"] == "test-owner/test-paired-stage1"
    assert metadata["title"] == "Test Paired Stage1"
    assert metadata["kernel_sources"] == [pipeline.PARENT_KERNEL]
    assert metadata["is_private"] is True
    assert metadata["enable_gpu"] is True
    lock = json.loads((destination / "lock.json").read_text())
    assert lock["planned_training_phases"] == 10
    assert lock["additional_labels"] == 0
    assert lock["test_accessed"] is False
    assert lock["promotion_eligible"] is False
    assert lock["stage0_training_performed"] is False
    assert worker.CONFIG["lock_sha256"] == sha256_file(destination / "lock.json")


@pytest.mark.parametrize("relative", ["payload.json", "job/run.py", "job/kernel-metadata.json"])
def test_locked_payload_and_submission_reject_tampering(prepared, tmp_path, relative):
    source, _ = prepared
    destination = tmp_path / "experiment"
    shutil.copytree(source, destination)
    with (destination / relative).open("a") as stream:
        stream.write("\nchanged\n")
    with pytest.raises(ValueError, match="changed after lock"):
        pipeline.verify_lock(destination)
    with pytest.raises(ValueError, match="never overwrite"):
        pipeline.prepare(destination)


def test_parent_adapter_hash_is_rechecked_without_mutating_the_real_parent(prepared, monkeypatch):
    destination, plan = prepared
    relative = "stage0/adapter_model.safetensors"
    changed_path = pipeline.PARENT_OUTPUT / "fold_1" / relative
    original_digest = pipeline.sha256_file
    monkeypatch.setattr(
        pipeline,
        "sha256_file",
        lambda path: "0" * 64 if path == changed_path else original_digest(path),
    )
    assert plan["parent_files"]["fold_1"][relative] != "0" * 64
    with pytest.raises(ValueError, match="Cold V0 parent artifact changed"):
        pipeline.verify_lock(destination)


@pytest.mark.parametrize(
    "change", ["training", "test_access", "contrastive", "screening", "numerical"]
)
def test_invalid_experiment_policy_fails_before_creating_a_lock(
    prepared, tmp_path, monkeypatch, change
):
    _, plan = prepared
    config = copy.deepcopy(plan["config"])
    if change == "training":
        config["training"]["stage1_epochs"] = 4
    elif change == "test_access":
        config["test_access"] = True
    elif change == "contrastive":
        config["contrastive"]["weight"] = 0.2
    elif change == "screening":
        config["screening"]["pseudo_total_strictly_above_frozen_tolerance"] = 632
    else:
        del config["distance_math_max_abs"]
    path = tmp_path / "invalid-config.yaml"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(pipeline, "CONFIG", path)
    destination = tmp_path / "invalid-experiment"
    with pytest.raises(ValueError):
        pipeline.prepare(destination)
    assert not destination.exists()
