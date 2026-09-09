from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from intent_mlops.training.contracts import TrainingOutputContract
from pipelines.run_kaggle_qwen3_v0 import DEFAULT_CONFIG, PROJECT_ROOT, prepare_job


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def test_prepare_job_embeds_versioned_stage0_split(tmp_path: Path) -> None:
    job_dir = prepare_job("test-owner", "test-v0", tmp_path / "job", DEFAULT_CONFIG)

    metadata = json.loads((job_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    config = json.loads((job_dir / "resolved_config.json").read_text(encoding="utf-8"))
    script = (job_dir / "qwen3_v0.py").read_text(encoding="utf-8")

    assert metadata["id"] == "test-owner/test-v0"
    assert metadata["is_private"] == "true"
    assert metadata["enable_gpu"] == "true"
    assert len(config["data"]["known_intents"]) == 90
    assert config["data"]["stage0_train_sha256"] == (
        "b3f17f0b86238d4a9d54315d843af5c080c43749393fa77b11d579b533df7a61"
    )
    assert "__INTENT_MLOPS_V0_CONFIG_JSON__" not in script
    compile(script, str(job_dir / "qwen3_v0.py"), "exec")


def test_rendered_job_reconstructs_exact_local_training_data(tmp_path: Path) -> None:
    job_dir = prepare_job("test-owner", "test-v0", tmp_path / "job", DEFAULT_CONFIG)
    script_path = job_dir / "qwen3_v0.py"
    spec = importlib.util.spec_from_file_location("rendered_qwen3_v0", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.WORKING_DIR = tmp_path / "working"
    module.INPUT_DIR = module.WORKING_DIR / "qwen3_v0_90_inputs"
    module.CONFIG["data"]["source_url"] = (
        PROJECT_ROOT / "data/raw/clinc150/data_full.json"
    ).as_uri()
    module.CONFIG["data"]["domains_url"] = (
        PROJECT_ROOT / "data/raw/clinc150/domains.json"
    ).as_uri()
    module._prepare_stage0_inputs()

    generated = module.INPUT_DIR / "train.jsonl"
    checked_in = (
        PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1/initial_train_stage0.jsonl"
    )
    assert generated.read_bytes() == checked_in.read_bytes()
    assert len((module.INPUT_DIR / "validation.jsonl").read_text().splitlines()) == 1_900
    assert len((module.INPUT_DIR / "test.jsonl").read_text().splitlines()) == 5_500


def test_output_contract_accepts_generative_adapter_without_fake_head(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    (bundle / "adapter").mkdir(parents=True)
    _write_json(bundle / "adapter/adapter_config.json", {"r": 8})
    (bundle / "adapter/adapter_model.safetensors").write_bytes(b"adapter")
    _write_json(bundle / "label_schema.json", {"schema_version": "stage0", "intents": []})
    (bundle / "predictions.parquet").write_bytes(b"parquet-placeholder")
    _write_json(
        bundle / "metrics.json",
        {
            "macro_f1": 0.9,
            "old_intent_f1": 0.9,
            "new_intent_f1": 0.9,
            "harmonic_f1": 0.9,
            "ood_auroc": 0.8,
            "ood_fpr95": 0.2,
            "forgetting": 0.0,
            "training_time_sec": 10.0,
        },
    )
    _write_json(
        bundle / "training_manifest.json",
        {
            "base_model": "Qwen/Qwen3-4B-Instruct-2507",
            "parent_model": "none",
            "data_version": "v0",
            "schema_version": "stage0",
            "strategy": "QLORA",
            "replay_version": "none",
            "serving_mode": "generative_label",
        },
    )

    metrics, manifest = TrainingOutputContract().validate(bundle)

    assert metrics.macro_f1 == 0.9
    assert manifest["serving_mode"] == "generative_label"
