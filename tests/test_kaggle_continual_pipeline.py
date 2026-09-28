from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot
from pipelines.run_kaggle_qwen3_continual import prepare_job

PROJECT_ROOT = Path(__file__).parents[1]


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _parent_bundle(root: Path, schema: dict) -> Path:
    adapter = root / "adapter"
    adapter.mkdir(parents=True)
    _write_json(adapter / "adapter_config.json", {"r": 8})
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    _write_json(root / "label_schema.json", schema)
    (root / "predictions.parquet").write_bytes(b"predictions")
    _write_json(
        root / "metrics.json",
        {
            "macro_f1": 0.9,
            "old_intent_f1": 0.9,
            "new_intent_f1": 0.0,
            "harmonic_f1": 0.0,
            "ood_auroc": 0.9,
            "ood_fpr95": 0.1,
            "forgetting": 0.0,
            "training_time_sec": 10.0,
        },
    )
    _write_json(
        root / "training_manifest.json",
        {
            "base_model": "Qwen/Qwen3-4B-Instruct-2507",
            "base_model_requested_revision": "main",
            "parent_model": "none",
            "model_version": "champion-v0",
            "data_version": "data-v0",
            "schema_version": "schema-v0",
            "strategy": "QLORA",
            "replay_version": "none",
            "serving_mode": "generative_label",
        },
    )
    return root


@pytest.mark.parametrize("continual_parent", [False, True])
def test_prepare_continual_job_runs_g1_and_embeds_parent_hashes(
    tmp_path: Path, continual_parent: bool,
) -> None:
    schema = {
        "schema_version": "schema-v0",
        "oos_label": "oos",
        "intents": [{"id": 0, "name": "old-a"}, {"id": 1, "name": "old-b"}],
    }
    parent_bundle = _parent_bundle(tmp_path / "parent", schema)
    if continual_parent:
        metrics = json.loads((parent_bundle / "metrics.json").read_text())
        metrics.pop("ood_auroc")
        metrics.pop("ood_fpr95")
        _write_json(parent_bundle / "metrics.json", metrics)
        manifest = json.loads((parent_bundle / "training_manifest.json").read_text())
        manifest.update(initialized_from_champion_adapter=True,
                        promotion_evaluation_performed=False,
                        ood_metrics_status="pending_frozen_promotion_evaluation",
                        training_policy_sha256="test-policy")
        _write_json(parent_bundle / "training_manifest.json", manifest)
    policy = yaml.safe_load(
        (PROJECT_ROOT / "configs/training_policy_stage1.yaml").read_text(encoding="utf-8")
    )
    snapshot = tmp_path / "snapshot"
    build_continual_training_snapshot(
        output_dir=snapshot,
        champion_schema=schema,
        parent_model={"model_version": "champion-v0",
                      "adapter_model_sha256": hashlib.sha256(b"adapter").hexdigest()},
        confirmed_new_rows=[
            {"sample_id": f"new-{index}", "text": "x", "label": "new-a"}
            for index in range(5)
        ],
        old_training_rows=[
            {"sample_id": f"train-{label}-{index}", "text": "x", "label": label}
            for label in ("old-a", "old-b")
            for index in range(5)
        ],
        validation_pool=[
            {"sample_id": f"val-{label}-{index}", "text": "x", "label": label}
            for label in ("old-a", "old-b", "new-a")
            for index in range(10)
        ],
        training_policy=policy,
        config=SnapshotConfig(
            candidate_version="candidate-v1",
            data_version="data-v1",
            schema_version="schema-v1",
            min_train_samples_per_new_intent=5,
            min_total_new_train_samples=5,
            replay_per_old_intent=0,
            replay_oos_samples=0,
            min_validation_samples_per_new_intent=10,
        ),
    )

    job = prepare_job(
        owner="owner",
        slug="candidate",
        snapshot=snapshot,
        parent_bundle=parent_bundle,
        parent_kernel="owner/champion-kernel",
        destination=tmp_path / "job",
    )

    resolved = json.loads((job / "resolved_config.json").read_text(encoding="utf-8"))
    metadata = json.loads((job / "kernel-metadata.json").read_text(encoding="utf-8"))
    script = (job / "qwen3_continual.py").read_text(encoding="utf-8")
    assert resolved["pre_training_data_gate"]["accepted"] is True
    assert resolved["parent_artifact"]["kernel_ref"] == "owner/champion-kernel"
    assert metadata["kernel_sources"] == ["owner/champion-kernel"]
    assert "__INTENT_MLOPS_CONTINUAL_CONFIG_JSON__" not in script
    compile(script, str(job / "qwen3_continual.py"), "exec")
    assert resolved["training"]["eval_steps"] == 1
    assert "snapshot_zlib_base64" in resolved
    assert "prompt_only_constrained_generation" in script
    spec = importlib.util.spec_from_file_location("continual_rendered", job / "qwen3_continual.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SNAPSHOT_DIR = tmp_path / "remote_snapshot"
    module._materialize_snapshot()
    for name in resolved["snapshot_sha256"]:
        assert (module.SNAPSHOT_DIR / name).read_bytes() == (snapshot / name).read_bytes()
    (parent_bundle / "adapter/adapter_model.safetensors").write_bytes(b"wrong-parent")
    with pytest.raises(ValueError, match="Parent adapter hash"):
        prepare_job(owner="owner", slug="candidate", snapshot=snapshot,
                    parent_bundle=parent_bundle, parent_kernel="owner/champion-kernel",
                    destination=tmp_path / "bad-job")
