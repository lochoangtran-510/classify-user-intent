"""Small synthetic artifacts for CPU packaging tests; never used for inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from intent_mlops.training.contracts import TrainingOutputContract
from pipelines.run_kaggle_qwen3_v0_eval import DEFAULT_PROTOTYPE_CONFIG, _resolve_config


@pytest.fixture
def stage0_bundles(tmp_path):
    root = Path(__file__).resolve().parents[1]
    registry = json.loads(
        (root / "data/processed/clinc_cgid_90_20_20_20_v1/label_registry.json").read_text()
    )
    known = registry["known_intents_after_stage"]["stage0"]
    parent = tmp_path / "fixture-parent"
    detector = tmp_path / "fixture-detector"

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True) + "\n")

    write(parent / "adapter/adapter_config.json", {"r": 8, "base_model_name_or_path": "Qwen/Qwen3-4B"})
    (parent / "adapter/adapter_model.safetensors").write_bytes(b"TEST-FIXTURE-NOT-MODEL-WEIGHTS")
    (parent / "predictions.parquet").write_bytes(b"TEST-FIXTURE-NOT-PREDICTIONS")
    write(parent / "label_schema.json", {
        "schema_version": registry["schema_version"],
        "intents": [{"intent_id": i, "name": label, "domain": registry["intent_to_domain"][label]}
                    for i, label in enumerate(known)],
    })
    write(parent / "metrics.json", {key: 0.0 for key in TrainingOutputContract.required_metrics})
    write(parent / "training_manifest.json", {
        "base_model": "Qwen/Qwen3-4B", "base_model_resolved_revision": "fixture-revision",
        "parent_model": "base", "model_version": "qwen3-v0-90", "stage": "stage0",
        "data_version": "fixture-data", "schema_version": registry["schema_version"],
        "strategy": "QLORA", "replay_version": "R0", "serving_mode": "generative_label",
    })
    config = _resolve_config(DEFAULT_PROTOTYPE_CONFIG, parent, "owner/qwen3-4b-qlora-v0-90")
    write(detector / "evaluation_manifest.json", {"parent_artifact": config["parent_artifact"]})
    write(detector / "threshold.json", {
        "detector_name": "prototype_cosine_distance", "threshold": 0.5,
        "selection_future_intent_samples": 0,
    })
    write(detector / "prototype_labels.json", {"labels": known})
    (detector / "prototype_detector.safetensors").write_bytes(b"TEST-FIXTURE-NOT-PROTOTYPES")
    return parent, detector


def pytest_collection_modifyitems(items):
    root = Path(__file__).resolve().parents[1]
    for item in items:
        for mark in item.iter_markers("local_artifact"):
            if not (root / mark.args[0]).is_file():
                item.add_marker(pytest.mark.skip(reason="Optional local research artifact unavailable: " + mark.args[0]))
