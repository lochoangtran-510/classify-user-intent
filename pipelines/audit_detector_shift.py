"""Separate score movement, calibration population and threshold sensitivity offline."""

import json
import runpy

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.simulation.batch_replay import write_json


def main():
    source = ROOT / "runtime/kaggle/cluster20-evaluation"
    out = ROOT / "runtime/experiments/cluster20-detector-shift"
    if out.exists():
        raise ValueError("Audit already exists; preserve the original result")
    out.mkdir(parents=True)
    helper = out / "calibration_helper.py"
    helper.write_text(
        (ROOT / "kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py")
        .read_text()
        .replace("__INTENT_MLOPS_V0_EVAL_CONFIG_JSON__", "{}")
    )
    select = runpy.run_path(str(helper), run_name="calibration_helper")["select_ood_threshold"]
    val = {
        r: pd.read_parquet(source / f"{r}_evaluation/validation_predictions.parquet").set_index(
            "source_sample_id"
        )
        for r in ("champion", "candidate")
    }
    thresholds = {
        r: json.loads((source / f"{r}_evaluation/threshold.json").read_text())["threshold"]
        for r in val
    }
    common = val["champion"].index
    assert set(common) <= set(val["candidate"].index)
    assert val["champion"].original_label.equals(val["candidate"].loc[common].original_label)
    known = sorted(val["champion"].query("category == 'known'").original_label.unique())
    all_known = sorted(val["candidate"].query("category == 'known'").original_label.unique())
    for frame in val.values():
        assert set(frame.category) == {"known", "true_oos"}
    shifts = {}
    for category in ("known", "true_oos"):
        ids = val["champion"].query("category == @category").index
        a, b = (
            val["champion"].loc[ids].prototype_distance,
            val["candidate"].loc[ids].prototype_distance,
        )
        shifts[category] = {
            "n": len(ids),
            "v0_median": float(a.median()),
            "v1_median": float(b.median()),
            "v0_p95": float(a.quantile(0.95)),
            "v1_p95": float(b.quantile(0.95)),
            "paired_delta_median": float((b - a).median()),
        }
    calibrations = {}
    for name, rows, labels in (
        ("v0_common", val["champion"], known),
        ("v1_common", val["candidate"].loc[common], known),
        ("v1_full", val["candidate"], all_known),
    ):
        rows = rows.copy()
        rows["oos_score"] = rows.prototype_distance
        threshold, metrics, _ = select(rows.to_dict("records"), labels, 0.02)
        calibrations[name] = {
            "threshold": threshold,
            "metrics": metrics,
            "auroc": roc_auc_score(rows.category.eq("true_oos"), rows.prototype_distance),
        }
    assert abs(calibrations["v1_full"]["threshold"] - thresholds["candidate"]) < 1e-10
    # Small, fixed diagnostic bootstrap of calibration only; never a promotion CI.
    rng = np.random.default_rng(42)
    frame = val["candidate"].copy()
    frame["oos_score"] = frame.prototype_distance
    groups = [g for _, g in frame.groupby("original_label", sort=True)]
    resampled = []
    for _ in range(30):
        sample = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        t, _, _ = select(sample.to_dict("records"), all_known, 0.02)
        resampled.append(t)
    # Freeze all diagnostic thresholds before opening already-seen test predictions.
    plan = {
        "thresholds_original": thresholds,
        "score_shifts_common_validation": shifts,
        "calibrations": calibrations,
        "bootstrap_thresholds": resampled,
        "bootstrap_scope": "30 calibration resamples seed42; descriptive, not promotion confidence interval",
        "test_previously_seen": True,
        "promotion_thresholds_changed": False,
        "input_sha256": {
            r: sha256_file(source / f"{r}_evaluation/validation_predictions.parquet") for r in val
        },
    }
    write_json(out / "calibration_audit.json", plan)
    validation_counterfactual = {}
    for role, threshold in thresholds.items():
        truth = frame.category.eq("true_oos")
        pred = frame.prototype_distance >= threshold
        validation_counterfactual[role] = {
            "threshold": threshold,
            "f1": f1_score(truth, pred),
            "tn_fp_fn_tp": confusion_matrix(truth, pred).ravel().tolist(),
        }
    validation_counterfactual["ood_prevalence_validation"] = float(
        frame.category.eq("true_oos").mean()
    )
    validation_counterfactual["bootstrap_quantiles"] = np.quantile(
        resampled, [0, 0.25, 0.5, 0.75, 1]
    ).tolist()
    validation_counterfactual["auroc_common"] = {k: v["auroc"] for k, v in calibrations.items()}
    a = pd.read_parquet(source / "champion_evaluation/test_predictions.parquet").set_index(
        "source_sample_id"
    )
    b = (
        pd.read_parquet(source / "candidate_evaluation/test_predictions.parquet")
        .set_index("source_sample_id")
        .loc[a.index]
    )
    mask = a.evaluation_slice.eq("ood")
    validation_counterfactual["ood_prevalence_test_slice"] = float(
        a.loc[mask, "reference_is_ood"].mean()
    )
    write_json(out / "validation_counterfactual.json", validation_counterfactual)
    assert a.reference_is_ood.equals(b.reference_is_ood)
    result = {"mode": "diagnostic_only_no_selection_or_promotion", "counterfactuals": {}}
    for name, table, threshold in (
        ("v0_original", a, thresholds["champion"]),
        ("v1_original", b, thresholds["candidate"]),
        ("v1_at_v0_threshold", b, thresholds["champion"]),
        ("v1_common_validation_threshold", b, calibrations["v1_common"]["threshold"]),
    ):
        part = table[mask]
        truth = part.reference_is_ood.to_numpy(bool)
        pred = part.prototype_distance.to_numpy() >= threshold
        tn, fp, fn, tp = confusion_matrix(truth, pred).ravel()
        result["counterfactuals"][name] = {
            "threshold": threshold,
            "f1": f1_score(truth, pred),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
    write_json(out / "test_diagnostic.json", result)
    print(
        json.dumps(
            {
                "shifts": shifts,
                "calibration_thresholds": {k: v["threshold"] for k, v in calibrations.items()},
                "calibration_bootstrap_range": [min(resampled), max(resampled)],
                **result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
