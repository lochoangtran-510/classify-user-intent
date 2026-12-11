"""Compute paired class-stratified bootstrap 95% CIs for Chapter 3 / Experiment A.

Reads the saved 5,500-row CLINC150 OOS+ test prediction CSVs under
``results/chapter3/`` (falling back to ``ketqua_cac_phuong_phap/`` if needed)
and computes exact paired class-stratified bootstrap 95% CIs (B=2,000, seed=42)
matching the promotion gate methodology in ``promotion.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CH3_DIR = PROJECT_ROOT / "results" / "chapter3"
LEGACY_RAW_DIR = PROJECT_ROOT / "ketqua_cac_phuong_phap"
DEFAULT_OUT_PATH = RESULTS_CH3_DIR / "paired_bootstrap_95ci.json"

PREDICTION_FILE_CANDIDATES: dict[str, tuple[Path, ...]] = {
    "Qwen3-4B QLoRA (run1)": (
        RESULTS_CH3_DIR / "backbones/qwen3_4b_qlora/test_predictions_5500_constrained.csv",
        LEGACY_RAW_DIR / "test_predictions_5500_constrained(2).csv",
    ),
    "Phi-4-mini QLoRA": (
        RESULTS_CH3_DIR / "backbones/phi4_mini_qlora/test_predictions_5500_constrained.csv",
        LEGACY_RAW_DIR / "test_predictions_5500_constrained.csv",
    ),
    "Llama-3.2-3B QLoRA": (
        RESULTS_CH3_DIR / "backbones/llama32_3b_qlora/test_predictions_5500_constrained.csv",
        LEGACY_RAW_DIR / "test_predictions_5500_constrained(1).csv",
    ),
    "SmolLM3-3B QLoRA": (
        RESULTS_CH3_DIR / "backbones/smollm3_3b_qlora/test_predictions_5500_constrained.csv",
        LEGACY_RAW_DIR / "kq smoll decode constraint/test_predictions_5500_constrained(1).csv",
    ),
    "Qwen3-4B LoRA FP16": (
        RESULTS_CH3_DIR / "peft_and_baselines/qwen3_4b_lora_fp16/test_predictions_5500.csv",
        LEGACY_RAW_DIR / "lora/test_predictions_5500_lora_constrained.csv",
    ),
    "Qwen3-4B QDoRA NF4": (
        RESULTS_CH3_DIR / "peft_and_baselines/qwen3_4b_qdora_nf4/test_predictions_5500.csv",
        LEGACY_RAW_DIR / "test_predictions_5500_qdora_constrained.csv",
    ),
    "Qwen3-4B QPiSSA NF4": (
        RESULTS_CH3_DIR / "peft_and_baselines/qwen3_4b_qpissa_nf4/test_predictions_5500.csv",
        LEGACY_RAW_DIR / "qpissa/test_predictions_5500_qpissa_constrained.csv",
    ),
    "Qwen3-4B Full-seq ablation": (
        RESULTS_CH3_DIR / "ablations/loss_full_sequence/test_predictions_5500.csv",
        LEGACY_RAW_DIR / "test_predictions_5500_full_sequence_constrained.csv",
    ),
    "ModernBERT Full FT (3-epoch)": (
        RESULTS_CH3_DIR / "peft_and_baselines/modernbert_3epoch/test_predictions_5500.csv",
        LEGACY_RAW_DIR / "test_predictions_5500_modernbert.csv",
    ),
    "ModernBERT Full FT (10-epoch)": (
        RESULTS_CH3_DIR / "peft_and_baselines/modernbert_10epoch/test_predictions_5500.csv",
    ),
}


def resolve_prediction_files() -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    for name, candidates in PREDICTION_FILE_CANDIDATES.items():
        for path in candidates:
            if path.is_file():
                resolved[name] = path
                break
        else:
            tried = ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in candidates)
            raise FileNotFoundError(f"Missing prediction CSV for {name}; tried: {tried}")
    return resolved


def _quantile(values: list[float], prob: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * prob
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (1.0 - (pos - lo)) + ordered[hi] * (pos - lo)


def _metrics_tuple(
    t: np.ndarray, p: np.ndarray, n_lbl: int, oos_id: int
) -> tuple[float, float, float, float]:
    acc = float((t == p).mean()) * 100.0
    tp = np.bincount(t[t == p], minlength=n_lbl)
    pc = np.bincount(p, minlength=n_lbl + 1)[:n_lbl]
    tc = np.bincount(t, minlength=n_lbl)
    denom = pc + tc
    mf1 = float(np.mean(np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 0.0))) * 100.0
    oos_rec = float(tp[oos_id] / tc[oos_id]) * 100.0 if tc[oos_id] else 0.0
    oos_f1 = float(2.0 * tp[oos_id] / denom[oos_id]) * 100.0 if denom[oos_id] else 0.0
    return acc, mf1, oos_rec, oos_f1


def compute_bootstrap_report(*, resamples: int = 2000, seed: int = 42) -> dict[str, Any]:
    prediction_files = resolve_prediction_files()
    ref_texts: list[str] | None = None
    ref_gold: list[str] | None = None
    raw_preds: dict[str, list[str]] = {}
    for name, path in prediction_files.items():
        df = pd.read_csv(path)
        pred_col = next(
            c
            for c in ("evaluation_prediction", "strict_prediction", "strict_pred", "prediction")
            if c in df.columns
        )
        texts = df["text"].astype(str).tolist()
        golds = df["gold"].astype(str).tolist()
        preds = df[pred_col].astype(str).tolist()
        if ref_texts is None:
            ref_texts, ref_gold = texts, golds
        elif texts != ref_texts or golds != ref_gold:
            raise ValueError(f"Row alignment mismatch in {name}: {path}")
        raw_preds[name] = preds

    assert ref_gold is not None
    labels = sorted(set(ref_gold))
    lmap = {lbl: idx for idx, lbl in enumerate(labels)}
    n_lbl = len(labels)
    oos_id = lmap["oos"]
    t_arr = np.array([lmap[g] for g in ref_gold], dtype=np.int64)
    p_arrs = {
        name: np.array([lmap.get(p, n_lbl) for p in preds], dtype=np.int64)
        for name, preds in raw_preds.items()
    }

    groups_map: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(ref_gold):
        groups_map[g].append(idx)
    groups = [groups_map[lbl] for lbl in labels]

    rng = random.Random(seed)
    boot_indices = [
        np.fromiter((rng.choice(grp) for grp in groups for _ in grp), dtype=np.int64)
        for _ in range(resamples)
    ]

    ref_name = "Qwen3-4B QLoRA (run1)"
    ref_pt = _metrics_tuple(t_arr, p_arrs[ref_name], n_lbl, oos_id)
    ref_boot = [
        _metrics_tuple(t_arr[idx], p_arrs[ref_name][idx], n_lbl, oos_id) for idx in boot_indices
    ]

    rows: dict[str, Any] = {}
    for name, p_arr in p_arrs.items():
        pt = _metrics_tuple(t_arr, p_arr, n_lbl, oos_id)
        boot = [_metrics_tuple(t_arr[idx], p_arr[idx], n_lbl, oos_id) for idx in boot_indices]

        def summarize(
            col: int,
            *,
            _boot: list[tuple[float, float, float, float]] = boot,
            _pt: tuple[float, float, float, float] = pt,
        ) -> dict[str, Any]:
            vals = [b[col] for b in _boot]
            dvals = [b[col] - r[col] for b, r in zip(_boot, ref_boot, strict=True)]
            d_lo, d_hi = _quantile(dvals, 0.025), _quantile(dvals, 0.975)
            return {
                "point": _pt[col],
                "ci95": [_quantile(vals, 0.025), _quantile(vals, 0.975)],
                "delta_vs_qwen3_run1": _pt[col] - ref_pt[col],
                "delta_ci95": [d_lo, d_hi],
                "significant_95": bool(d_lo > 0.0 or d_hi < 0.0),
            }

        rows[name] = {
            "source_file": str(prediction_files[name].relative_to(PROJECT_ROOT)),
            "accuracy": summarize(0),
            "macro_f1": summarize(1),
            "oos_recall": summarize(2),
            "oos_f1": summarize(3),
        }

    return {
        "bootstrap": {
            "method": "paired_class_stratified_percentile",
            "resamples": resamples,
            "seed": seed,
        },
        "reference_model": ref_name,
        "test_samples": len(ref_gold),
        "validation_oos_f1_summary_3100": {
            "Qwen3-4B QLoRA (Table 3.2/3.3 controlled)": 91.37,
            "Qwen3-4B QLoRA (run1)": 89.95,
            "Qwen3-4B QDoRA NF4": 90.72,
            "Qwen3-4B QPiSSA NF4": 90.26,
            "Qwen3-4B LoRA FP16": 89.80,
            "Llama-3.2-3B QLoRA": 89.13,
            "SmolLM3-3B QLoRA": 88.21,
            "Qwen2.5-3B QLoRA": 86.91,
            "Phi-4-mini QLoRA": 85.56,
            "ModernBERT Full FT (10-epoch)": 83.58,
            "ModernBERT Full FT (3-epoch)": 77.60,
            "Qwen3-4B Zero-shot NF4": 11.06,
        },
        "models": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compute paired class-stratified bootstrap 95% CIs for Chapter 3 benchmark."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON path (default: results/chapter3/paired_bootstrap_95ci.json).",
    )
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    report = compute_bootstrap_report(resamples=args.resamples, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
