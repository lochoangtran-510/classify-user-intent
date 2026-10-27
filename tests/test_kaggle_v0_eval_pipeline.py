from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from pipelines.run_kaggle_qwen3_v0_eval import (
    DEFAULT_CONFIG,
    DEFAULT_PROTOTYPE_CONFIG,
    prepare_job,
)


def _load_rendered_module(script_path: Path):
    spec = importlib.util.spec_from_file_location("rendered_qwen3_v0_eval", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_job_pins_parent_adapter_and_disallows_training(tmp_path: Path, stage0_bundles) -> None:
    parent_ref = "test-owner/qwen3-4b-qlora-v0-90"
    job_dir = prepare_job(
        "test-owner",
        "test-v0-eval",
        parent_ref,
        tmp_path / "job",
        DEFAULT_CONFIG,
        stage0_bundles[0],
    )

    metadata = json.loads((job_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    config = json.loads((job_dir / "resolved_config.json").read_text(encoding="utf-8"))
    script = (job_dir / "qwen3_v0_eval.py").read_text(encoding="utf-8")

    assert metadata["id"] == "test-owner/test-v0-eval"
    assert metadata["kernel_sources"] == [parent_ref]
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert config["parent_artifact"]["model_version"] == "qwen3-v0-90"
    assert len(config["data"]["known_intents"]) == 90
    assert config["calibration"]["include_future_intents"] is False
    assert "Trainer(" not in script
    assert ".train()" not in script
    assert 'gradient_updates": 0' in script
    assert "__INTENT_MLOPS_V0_EVAL_CONFIG_JSON__" not in script
    compile(script, str(job_dir / "qwen3_v0_eval.py"), "exec")


def test_threshold_is_selected_on_validation_under_known_f1_constraint(
    tmp_path: Path, stage0_bundles,
) -> None:
    job_dir = prepare_job(
        "test-owner",
        "test-v0-eval",
        "test-owner/qwen3-4b-qlora-v0-90",
        tmp_path / "job",
        DEFAULT_CONFIG,
        stage0_bundles[0],
    )
    module = _load_rendered_module(job_dir / "qwen3_v0_eval.py")
    rows = [
        {
            "category": "known",
            "expected_label": "a",
            "known_label": "a",
            "oos_score": 0.10,
        },
        {
            "category": "known",
            "expected_label": "b",
            "known_label": "b",
            "oos_score": 0.65,
        },
        {
            "category": "true_oos",
            "expected_label": "oos",
            "known_label": "a",
            "oos_score": 0.90,
        },
        {
            "category": "true_oos",
            "expected_label": "oos",
            "known_label": "b",
            "oos_score": 0.80,
        },
        {
            "category": "true_oos",
            "expected_label": "oos",
            "known_label": "a",
            "oos_score": 0.60,
        },
    ]

    threshold, selection, predictions = module.select_ood_threshold(rows, ["a", "b"], 0.0)

    assert threshold == 0.80
    assert selection["ood_f1"] == 0.8
    assert selection["known_macro_f1_drop"] == 0.0
    assert [row["predicted_label"] for row in predictions] == ["a", "b", "oos", "oos", "a"]


def test_evaluation_builder_excludes_future_intents_from_validation(tmp_path: Path, stage0_bundles) -> None:
    job_dir = prepare_job(
        "test-owner",
        "test-v0-eval",
        "test-owner/qwen3-4b-qlora-v0-90",
        tmp_path / "job",
        DEFAULT_CONFIG,
        stage0_bundles[0],
    )
    module = _load_rendered_module(job_dir / "qwen3_v0_eval.py")
    module.WORKING_DIR = tmp_path / "working"
    module.EVAL_INPUT_DIR = module.WORKING_DIR / "inputs"
    module.CONFIG["data"]["source_url"] = (
        Path(__file__).resolve().parents[1] / "data/raw/clinc150/data_full.json"
    ).as_uri()
    module.CONFIG["data"]["domains_url"] = (
        Path(__file__).resolve().parents[1] / "data/raw/clinc150/domains.json"
    ).as_uri()

    module._prepare_evaluation_inputs()

    validation = module._load_jsonl(module.EVAL_INPUT_DIR / "validation.jsonl")
    test = module._load_jsonl(module.EVAL_INPUT_DIR / "test.jsonl")
    assert len(validation) == 1_900
    assert len(test) == 5_500
    assert {row["category"] for row in validation} == {"known", "true_oos"}
    assert sum(row["category"] == "future_intent" for row in test) == 1_800


def test_prototype_profile_uses_only_stage0_known_train_rows(tmp_path: Path, stage0_bundles) -> None:
    job_dir = prepare_job(
        "test-owner",
        "test-v0-prototype",
        "test-owner/qwen3-4b-qlora-v0-90",
        tmp_path / "job",
        DEFAULT_PROTOTYPE_CONFIG,
        stage0_bundles[0],
    )
    module = _load_rendered_module(job_dir / "qwen3_v0_eval.py")
    module.WORKING_DIR = tmp_path / "working"
    module.EVAL_INPUT_DIR = module.WORKING_DIR / "inputs"
    module.CONFIG["data"]["source_url"] = (
        Path(__file__).resolve().parents[1] / "data/raw/clinc150/data_full.json"
    ).as_uri()
    module.CONFIG["data"]["domains_url"] = (
        Path(__file__).resolve().parents[1] / "data/raw/clinc150/domains.json"
    ).as_uri()

    module._prepare_evaluation_inputs()

    prototype_rows = module._load_jsonl(module.EVAL_INPUT_DIR / "prototype_train.jsonl")
    validation = module._load_jsonl(module.EVAL_INPUT_DIR / "validation.jsonl")
    assert len(prototype_rows) == 7_200
    assert {row["label"] for row in prototype_rows} == set(module.CONFIG["data"]["known_intents"])
    assert all(row["label"] != "oos" for row in prototype_rows)
    assert all(row["category"] != "future_intent" for row in validation)


def test_detector_and_threshold_selection_never_needs_future_intents(
    tmp_path: Path, stage0_bundles,
) -> None:
    job_dir = prepare_job(
        "test-owner",
        "test-v0-prototype",
        "test-owner/qwen3-4b-qlora-v0-90",
        tmp_path / "job",
        DEFAULT_PROTOTYPE_CONFIG,
        stage0_bundles[0],
    )
    module = _load_rendered_module(job_dir / "qwen3_v0_eval.py")
    rows = [
        {
            "category": "known",
            "expected_label": "a",
            "known_label": "a",
            "explicit_oos_score": 0.05,
            "prototype_distance": 0.10,
        },
        {
            "category": "known",
            "expected_label": "b",
            "known_label": "b",
            "explicit_oos_score": 0.18,
            "prototype_distance": 0.15,
        },
        {
            "category": "true_oos",
            "expected_label": "oos",
            "known_label": "a",
            "explicit_oos_score": 0.20,
            "prototype_distance": 0.90,
        },
        {
            "category": "true_oos",
            "expected_label": "oos",
            "known_label": "b",
            "explicit_oos_score": 0.15,
            "prototype_distance": 0.80,
        },
    ]

    detector, threshold, selection, predictions, comparisons = module.select_ood_detector(
        rows,
        ["a", "b"],
        ["explicit_oos_probability", "prototype_cosine_distance"],
        0.0,
    )

    assert detector == "prototype_cosine_distance"
    assert threshold == 0.80
    assert selection["ood_f1"] == 1.0
    assert len(comparisons) == 2
    assert [row["predicted_label"] for row in predictions] == ["a", "b", "oos", "oos"]
