import importlib.util
import json

import numpy as np
import pytest

from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.intent_exclusion import expand_payload, make_episode, validate_episode
from pipelines.run_intent_exclusion import analyze, measure, prepare, verify_lock


def row(sample, label, text=None):
    return {"source_sample_id": sample, "label": label, "text": text or sample}


def test_exclusion_covers_both_stages_and_prototypes():
    stage0 = [row("train-a", "a"), row("train-b", "b"), row("oos-train", "oos")]
    new = [row("train-c", "c"), row("train-d", "d")]
    episode = make_episode(
        "fold",
        ["b", "d"],
        ["a", "b", "c", "d"],
        stage0,
        new,
        [row("replay-a", "a"), row("replay-b", "b")],
    )
    counts = validate_episode(episode, [row("validation", "b")])
    assert episode["labels"] == ["a", "c"]
    assert set(counts["stage0"]) == {"a", "oos"}
    assert set(counts["stage1"]) == {"a", "c"}
    assert set(counts["prototype"]) == {"a", "c"}
    # A contaminated parent corpus must fail before any GPU launch.
    episode["stage0"].append(row("hidden", "b"))
    with pytest.raises(ValueError, match="Hidden"):
        validate_episode(episode, [row("validation", "b")])


def test_different_ids_do_not_hide_text_leakage_or_untrained_prototypes():
    episode = make_episode(
        "fold", [], ["a"], [row("train", "a", "Some  TEXT")], [], [row("replay", "a")]
    )
    with pytest.raises(ValueError, match="overlaps evaluation"):
        validate_episode(episode, [row("other-id", "a", " some text ")])
    episode["prototype"] = [row("not-trained", "a")]
    with pytest.raises(ValueError, match="only fine-tuning"):
        validate_episode(episode, [row("validation", "a")])


@pytest.fixture
def prepared(tmp_path):
    from pipelines.run_intent_exclusion import PREVIOUS

    if not PREVIOUS.is_file():
        pytest.skip("Requires local historical validation/snapshot artifacts")
    destination = tmp_path / "experiment"
    plan = prepare(destination, owner="test-owner", slug="test-exclusion")
    return destination, plan


def test_real_prepared_suite_and_rendered_worker_have_no_hidden_training(prepared):
    destination, plan = prepared
    verify_lock(destination)
    payload = expand_payload(json.loads((destination / "payload.json").read_text()))
    assert len(payload["episodes"]) == 6
    assert plan["excluded_text_overlap_ids"]["stage0"] == ["clinc_train_07424"]
    for episode in payload["episodes"]:
        counts = validate_episode(episode, payload["evaluation"])
        assert counts == plan["counts"][episode["name"]]
        if episode["name"] != "full_control":
            assert len(episode["hidden_intents"]) in {20, 21}
            assert all(
                r["label"] not in episode["hidden_intents"]
                for stage in ["stage0", "stage1", "prototype"]
                for r in episode[stage]
            )
    assert all(set(r) == {"source_sample_id", "text"} for r in payload["evaluation"])
    path = destination / "job/run.py"
    assert path.stat().st_size < 1_000_000
    spec = importlib.util.spec_from_file_location("exclusion_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.payload() == payload
    assert module.messages("hello")[0]["content"].endswith("punctuation, or additional text.")
    assert module.messages("hello", "stage1")[0]["content"].endswith("explanation or punctuation.")
    metadata = json.loads((destination / "job/kernel-metadata.json").read_text())
    assert metadata["kernel_sources"] == []  # No historical adapter can enter the new lineage.
    assert metadata["is_private"] is True


def test_lock_refuses_overwrite_and_tampering(prepared):
    destination, _ = prepared
    with pytest.raises(ValueError, match="existing lock"):
        prepare(destination)
    (destination / "job/run.py").write_text("changed")
    with pytest.raises(ValueError, match="Job changed"):
        verify_lock(destination)


def test_thresholds_use_only_retained_known_calibration():
    # 200 known calibration rows are enough for the locked tolerance rule.
    truth = (
        [{"original_label": "a"}] * 400
        + [{"original_label": "b"}] * 40
        + [{"original_label": "oos"}] * 20
    )
    calibration = np.array(
        [True] * 200 + [False] * 200 + [True] * 20 + [False] * 20 + [True] * 10 + [False] * 10
    )
    matrix = np.concatenate([np.linspace(0.1, 0.3, 400), np.full(40, 0.6), np.full(20, 0.9)])[
        :, None
    ]
    plan = {
        "config": {"known_false_positive_budget": 0.03, "confidence": 0.95},
        "old_labels": ["a"],
        "new_labels": ["b"],
    }
    baseline = measure(matrix, ["a"], truth, calibration, ["b"], plan)
    changed = matrix.copy()
    changed[400:] = 1
    tested = measure(changed, ["a"], truth, calibration, ["b"], plan)
    for method in baseline["methods"]:
        assert baseline["methods"][method]["threshold"] == tested["methods"][method]["threshold"]
        assert baseline["methods"][method]["pseudo"] == {"n": 20, "flagged": 20, "rate": 1.0}
        assert baseline["methods"][method]["true_oos"]["n"] == 10


def test_prototype_removal_changes_scores_without_retraining():
    truth = (
        [{"original_label": "a"}] * 400
        + [{"original_label": "b"}] * 40
        + [{"original_label": "oos"}] * 20
    )
    calibration = np.array(
        [True] * 200 + [False] * 200 + [True] * 20 + [False] * 20 + [True] * 10 + [False] * 10
    )
    matrix = np.array([[0.2, 0.8]] * 400 + [[0.7, 0.1]] * 40 + [[0.9, 0.9]] * 20)
    plan = {
        "config": {"known_false_positive_budget": 0.03, "confidence": 0.95},
        "old_labels": ["a"],
        "new_labels": ["b"],
    }
    full = measure(matrix, ["a", "b"], truth, calibration, ["b"], plan)
    masked = measure(matrix[:, :1], ["a"], truth, calibration, ["b"], plan)
    assert full["methods"]["current_quantile_3pct"]["pseudo"]["flagged"] == 0
    assert masked["methods"]["current_quantile_3pct"]["pseudo"]["flagged"] == 20


def synthetic_download(destination, plan):
    """Exercise analysis with fake artifact bytes; this is never a research result."""
    output = destination / "download/intent_exclusion"
    output.mkdir(parents=True)
    lock_hash = sha256_file(destination / "lock.json")

    def write(path, value):
        path.write_text(json.dumps(value))

    write(output / "complete.json", {"lock_sha256": lock_hash, "episodes": plan["episode_names"]})
    write(output / "execution.json", {"script_sha256": sha256_file(destination / "job/run.py")})
    truth = [
        json.loads(line) for line in (destination / "audit_rows.jsonl").read_text().splitlines()
    ]
    for name in plan["episode_names"]:
        root = output / name
        parent = None
        hidden = [] if name == "full_control" else plan["folds"][int(name[-1]) - 1]
        for stage in ["stage0", "stage1"]:
            train = root / stage
            train.mkdir(parents=True)
            (train / "adapter_model.safetensors").write_bytes(f"fake {name} {stage}".encode())
            write(train / "adapter_config.json", {"fake": True})
            digest = sha256_file(train / "adapter_model.safetensors")
            hyper = plan["config"]["training"]
            steps = (
                int(
                    np.ceil(
                        sum(plan["counts"][name][stage].values())
                        / hyper["target_effective_batch_size"]
                    )
                )
                * hyper[f"{stage}_epochs"]
            )
            write(
                train / "training_manifest.json",
                {
                    "episode": name,
                    "stage": stage,
                    "lock_sha256": lock_hash,
                    "payload_sha256": plan["payload_sha256"],
                    "adapter_sha256": digest,
                    "adapter_config_sha256": sha256_file(train / "adapter_config.json"),
                    "parent_adapter_sha256": parent,
                    "counts": plan["counts"][name][stage],
                    "hidden_intents": hidden,
                    "base_revision": plan["config"]["model"]["revision"],
                    "checkpoint_selection": "fixed_final_epoch_no_validation",
                    "initialization": "fresh_base_lora"
                    if stage == "stage0"
                    else "own_episode_stage0",
                    "optimizer_steps": steps,
                    "final_epoch": hyper[f"{stage}_epochs"],
                    "validation_accessed": False,
                    "test_accessed": False,
                },
            )
            parent = digest
        features = root / "features"
        features.mkdir()
        labels = [l for l in plan["labels"] if l not in hidden]
        matrix = np.full((len(truth), len(labels)), 0.7, dtype=np.float32)
        for i, r in enumerate(truth):
            if r["original_label"] in labels:
                matrix[i, labels.index(r["original_label"])] = 0.2
        np.save(features / "distances.npy", matrix)
        np.save(features / "embeddings.npy", np.zeros((len(truth), 2)))
        (features / "prototypes.safetensors").write_bytes(b"fake prototypes")
        write(features / "labels.json", labels)
        write(features / "event_ids.json", [r["source_sample_id"] for r in truth])
        names = [
            "distances.npy",
            "embeddings.npy",
            "prototypes.safetensors",
            "labels.json",
            "event_ids.json",
        ]
        write(
            features / "manifest.json",
            {
                "episode": name,
                "lock_sha256": lock_hash,
                "payload_sha256": plan["payload_sha256"],
                "adapter_sha256": parent,
                "prototype_counts": plan["counts"][name]["prototype"],
                "training_performed": False,
                "test_accessed": False,
                "artifact_sha256": {n: sha256_file(features / n) for n in names},
            },
        )
    return output


def test_analysis_verifies_lineage_and_reports_paired_contrasts(prepared):
    destination, plan = prepared
    output = synthetic_download(destination, plan)
    result = analyze(destination, output)
    assert not result["promotion_eligible"] and not result["test_accessed"]
    assert len(result["results"]) == 5
    for fold in result["results"]:
        assert fold["deltas"]["prototype_removal"]["current_quantile_3pct"]["pseudo_recall"] == 1
        assert (
            fold["arms"]["excluded_retained_bank"]["methods"]["current_quantile_3pct"]["known"][
                "flagged"
            ]
            == 0
        )
    with pytest.raises(ValueError, match="existing results"):
        analyze(destination, output)


def test_analysis_rejects_wrong_parent_before_reporting(prepared):
    destination, plan = prepared
    output = synthetic_download(destination, plan)
    path = output / "fold_1/stage1/training_manifest.json"
    value = json.loads(path.read_text())
    value["parent_adapter_sha256"] = "historical-v0"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="training lineage"):
        analyze(destination, output)
    assert not (destination / "results.json").exists()
