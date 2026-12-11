from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from pipelines.analyze_exp_a_bootstrap import resolve_prediction_files

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks" / "chapter3_static_benchmark"
RESULTS_CH3_DIR = PROJECT_ROOT / "results" / "chapter3"
RESULTS_CH4_DIR = PROJECT_ROOT / "results" / "chapter4_continual"

SECRET_PATTERN = re.compile(
    r"(hf_[A-Za-z0-9]{15,}|ghp_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{30,}|"
    r"sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"
)


def test_chapter3_and_modernbert_notebooks_are_valid_and_secret_free() -> None:
    expected_ch3 = [
        "01_qwen3_4b_qlora_nf4_train.ipynb",
        "02_llama32_3b_qlora_nf4_train.ipynb",
        "03_phi4_mini_qlora_nf4_train.ipynb",
        "04_phi4_mini_qlora_nf4_eval_5500.ipynb",
        "05_smollm3_3b_qlora_nf4_train.ipynb",
        "06_qwen3_4b_zeroshot_nf4_eval.ipynb",
        "07_qwen3_4b_lora_fp16_train.ipynb",
        "08_qwen3_4b_qdora_nf4_train.ipynb",
        "09_qwen3_4b_qpissa_nf4_train_and_eval.ipynb",
    ]
    paths = [NOTEBOOKS_DIR / name for name in expected_ch3] + [
        PROJECT_ROOT / "kaggle/modernbert_10epoch/modernbert_10epoch.ipynb",
        PROJECT_ROOT / "kaggle/modernbert_10epoch_eval/modernbert_eval.ipynb",
    ]
    for path in paths:
        assert path.is_file(), f"Missing notebook: {path}"
        raw = path.read_text(encoding="utf-8")
        assert not SECRET_PATTERN.search(raw), f"Potential secret found in {path}"
        nb = json.loads(raw)
        assert nb.get("nbformat", 0) >= 4
        code_cells = [
            c
            for c in nb.get("cells", [])
            if c.get("cell_type") == "code" and "".join(c.get("source", [])).strip()
        ]
        assert code_cells, f"Notebook has no non-empty code cells: {path}"


def test_chapter3_summary_tables_and_bootstrap_report_integrity() -> None:
    summary = json.loads((RESULTS_CH3_DIR / "summary_tables.json").read_text(encoding="utf-8"))
    assert len(summary["table_3_2_backbones_free_vs_constrained"]) == 10
    assert len(summary["table_3_3_continuous_oos_backbones"]) == 5
    assert len(summary["table_3_4_and_3_5_peft_zeroshot_modernbert"]) == 7

    qwen_row = next(
        r
        for r in summary["table_3_2_backbones_free_vs_constrained"]
        if r["model"] == "Qwen3-4B (Proposed)"
    )
    assert qwen_row["acc_pct"] == 94.15
    assert qwen_row["oos_f1_pct"] == 87.58
    assert qwen_row["invalid_count"] == 0

    v0_proto = summary["table_3_7_v0_ood_handover"]["prototype_cosine_distance"]
    assert v0_proto["test_ood_auroc_pct"] == 97.05
    assert v0_proto["test_ood_f1_pct"] == 75.78
    assert v0_proto["test_fpr95_pct"] == 13.85

    boot = json.loads((RESULTS_CH3_DIR / "paired_bootstrap_95ci.json").read_text(encoding="utf-8"))
    assert boot["test_samples"] == 5500
    assert boot["bootstrap"]["resamples"] == 2000
    assert "ModernBERT Full FT (3-epoch)" in boot["models"]
    assert "ModernBERT Full FT (10-epoch)" in boot["models"]
    assert boot["models"]["Qwen3-4B LoRA FP16"]["accuracy"]["significant_95"] is True
    assert boot["models"]["Qwen3-4B QDoRA NF4"]["accuracy"]["significant_95"] is False
    assert boot["models"]["Qwen3-4B QPiSSA NF4"]["accuracy"]["significant_95"] is False


def test_chapter3_prediction_csvs_resolve_and_align_on_5500_rows() -> None:
    resolved = resolve_prediction_files()
    assert len(resolved) == 10
    ref_pairs: list[tuple[str, str]] | None = None
    for name, path in resolved.items():
        assert path.is_relative_to(RESULTS_CH3_DIR), f"{name} did not resolve under results/chapter3"
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 5500, f"{name} expected 5500 rows, got {len(rows)}"
        pairs = [(r["text"], r["gold"]) for r in rows]
        if ref_pairs is None:
            ref_pairs = pairs
        else:
            assert pairs == ref_pairs, f"Row alignment mismatch for {name}"


def test_chapter3_oos_scores_and_threshold_artifacts() -> None:
    oos_pairs = [
        (
            RESULTS_CH3_DIR / "backbones/qwen3_4b_qlora/validation_oos_scores.csv",
            RESULTS_CH3_DIR / "backbones/qwen3_4b_qlora/test_oos_scores.csv",
        ),
        (
            RESULTS_CH3_DIR / "peft_and_baselines/qwen3_4b_qdora_nf4/validation_oos_scores.csv",
            RESULTS_CH3_DIR / "peft_and_baselines/qwen3_4b_qdora_nf4/test_oos_scores.csv",
        ),
        (
            RESULTS_CH3_DIR / "peft_and_baselines/qwen3_4b_qpissa_nf4/validation_oos_scores.csv",
            RESULTS_CH3_DIR / "peft_and_baselines/qwen3_4b_qpissa_nf4/test_oos_scores.csv",
        ),
    ]
    for val_csv, test_csv in oos_pairs:
        with val_csv.open(encoding="utf-8") as vh:
            assert sum(1 for _ in csv.DictReader(vh)) == 3100
        with test_csv.open(encoding="utf-8") as th:
            assert sum(1 for _ in csv.DictReader(th)) == 5500

    ablation_csv = RESULTS_CH3_DIR / "ablations/threshold_sensitivity/threshold_ablation_val_to_test.csv"
    with ablation_csv.open(encoding="utf-8") as fh:
        assert sum(1 for _ in csv.DictReader(fh)) == 6


def test_chapter4_summary_artifacts_parse_and_have_no_local_paths() -> None:
    expected = [
        "multiseed_summary.json",
        "query_walkthrough_examples.json",
        "modal_6000_latency_performance.json",
        "gcp_e2_medium_verification.json",
    ]
    for filename in expected:
        path = RESULTS_CH4_DIR / filename
        assert path.is_file(), f"Missing Chapter 4 summary: {path}"
        raw = path.read_text(encoding="utf-8")
        assert "/home/" not in raw, f"Hardcoded local path leaked into {path}"
        assert not SECRET_PATTERN.search(raw), f"Potential secret found in {path}"
        parsed = json.loads(raw)
        assert isinstance(parsed, dict) and parsed
