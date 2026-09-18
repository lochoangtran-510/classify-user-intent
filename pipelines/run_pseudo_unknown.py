"""Prepare one validation-only feature job and analyze a predeclared detector holdout."""

import argparse
import base64
import json
import runpy
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.pseudo_unknown import (
    budget_threshold,
    calibration_ids,
    intent_folds,
    masked_distance,
)
from intent_mlops.simulation.batch_replay import write_json

PREPARED = ROOT / "runtime/kaggle/prepared-pseudo-unknown"
VALIDATION = (
    ROOT / "runtime/kaggle/cluster20-evaluation/candidate_evaluation/validation_predictions.parquet"
)
BUNDLE = VALIDATION.parent
ADAPTER = ROOT / "runtime/kaggle/qwen3-v1-cluster20-live/qwen3_continual_bundle"


def prepare():
    if PREPARED.exists():
        raise ValueError("Prepared plan exists; preserve the predeclared experiment")
    frame = pd.read_parquet(VALIDATION)
    assert set(frame.category) == {"known", "true_oos"}
    config = yaml.safe_load((ROOT / "configs/pseudo_unknown_stage1.yaml").read_text())
    policy = yaml.safe_load((ROOT / "configs/promotion_development.yaml").read_text())
    assert config["known_false_positive_budget"] == policy["selected"]["known_fpr_budget"]
    source = json.loads((BUNDLE / "resolved_evaluation_config.json").read_text())
    labels = source["data"]["known_intents"]
    snapshot = json.loads(
        (
            ROOT
            / "runtime/modal/live/sessions/20260913T091311-75b24ac1/snapshot/promotion_data_manifest.json"
        ).read_text()
    )
    plan = {
        "config": config,
        "calibration_ids": sorted(calibration_ids(frame)),
        "folds": intent_folds(snapshot["old_intents"], snapshot["new_intents"], config["folds"]),
        "validation_sha256": sha256_file(VALIDATION),
        "labels": labels,
        "adapter_sha256": sha256_file(ADAPTER / "adapter/adapter_model.safetensors"),
        "limitations": [
            "adapter and checkpoint selection saw these intents/validation",
            "detector-only masking; not genuinely unseen intent evaluation",
            "no test or future Stage-1 labels used; no promotion from this result",
        ],
    }
    assert {label for fold in plan["folds"] for label in fold} == set(labels)
    PREPARED.mkdir(parents=True)
    write_json(PREPARED / "plan.json", plan)
    public = frame[["source_sample_id", "text"]].to_dict("records")
    feature_config = {
        "public_rows": base64.b64encode(zlib.compress(json.dumps(public).encode())).decode(),
        "plan_sha256": sha256_file(PREPARED / "plan.json"),
        "labels": labels,
        "adapter_sha256": plan["adapter_sha256"],
        "adapter_config_sha256": sha256_file(ADAPTER / "adapter/adapter_config.json"),
        "training_manifest_sha256": sha256_file(ADAPTER / "training_manifest.json"),
        "prototype_sha256": sha256_file(BUNDLE / "prototype_detector.safetensors"),
        "prototype_labels_sha256": sha256_file(BUNDLE / "prototype_labels.json"),
        "base_model": source["parent_artifact"]["base_model"],
        "revision": source["parent_artifact"]["base_model_revision"],
        "max_length": source["model"]["max_length"],
        "validation_sha256": plan["validation_sha256"],
    }
    script = (
        (ROOT / "kaggle/detector_features/extract.py")
        .read_text()
        .replace("__FEATURE_CONFIG__", json.dumps(feature_config))
    )
    compile(script, "extract.py", "exec")
    (PREPARED / "extract.py").write_text(script)
    write_json(
        PREPARED / "kernel-metadata.json",
        {
            "id": "trnhongxunlc/cluster20-pseudo-unknown-features",
            "title": "Cluster20 Pseudo Unknown Features",
            "code_file": "extract.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "model_sources": [],
            "kernel_sources": [
                "trnhongxunlc/qwen3-v1-cluster20-live-20260913",
                "trnhongxunlc/qwen3-cluster20-paired-eval-20260914",
            ],
        },
    )
    print("Prepared:", PREPARED)


def analyze(output, features=None):
    if output.exists():
        raise ValueError("Output exists; keep immutable results")
    plan = json.loads((PREPARED / "plan.json").read_text())
    assert sha256_file(VALIDATION) == plan["validation_sha256"]
    frame = pd.read_parquet(VALIDATION)
    labels = plan["labels"]
    matrix = None
    parity = None
    if features:
        manifest = json.loads((features / "manifest.json").read_text())
        assert manifest["plan_sha256"] == sha256_file(PREPARED / "plan.json")
        assert manifest["adapter_sha256"] == plan["adapter_sha256"]
        assert not manifest["test_accessed"] and not manifest["training_performed"]
        for name, h in manifest["artifact_sha256"].items():
            assert sha256_file(features / name) == h
        assert (
            json.loads((features / "event_ids.json").read_text()) == frame.source_sample_id.tolist()
        )
        assert json.loads((features / "labels.json").read_text()) == labels
        matrix = np.load(features / "distances.npy", allow_pickle=False)
        assert matrix.shape == (len(frame), len(labels)) and np.isfinite(matrix).all()
        parity = float(np.max(np.abs(matrix.min(axis=1) - frame.prototype_distance.to_numpy())))
        assert parity <= plan["config"]["feature_parity_max_abs_error"], (
            "Feature parity failed; stop interpretation"
        )
    output.mkdir(parents=True)
    helper = output / "calibration_helper.py"
    helper.write_text(
        (ROOT / "kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py")
        .read_text()
        .replace("__INTENT_MLOPS_V0_EVAL_CONFIG_JSON__", "{}")
    )
    select = runpy.run_path(str(helper), run_name="calibration_helper")["select_ood_threshold"]
    calibration = frame.source_sample_id.isin(plan["calibration_ids"]).to_numpy()
    results = []
    groups = [("full_bank", [])] + (
        [(f"fold_{i + 1}", hidden) for i, hidden in enumerate(plan["folds"])] if features else []
    )
    for fold, hidden in groups:
        known = (
            frame.category.eq("known").to_numpy() & ~frame.original_label.isin(hidden).to_numpy()
        )
        pseudo = frame.original_label.isin(hidden).to_numpy()
        oos = frame.category.eq("true_oos").to_numpy()
        scores = (
            masked_distance(matrix, labels, hidden)
            if features
            else frame.prototype_distance.to_numpy()
        )
        rows = frame[calibration & (known | oos)].copy()
        rows["oos_score"] = scores[calibration & (known | oos)]
        t_ref, _, _ = select(rows.to_dict("records"), [s for s in labels if s not in hidden], 0.02)
        thresholds = {
            "validation_f1_reference": t_ref,
            "known_quantile_budget": budget_threshold(
                scores[calibration & known], plan["config"]["known_false_positive_budget"]
            ),
        }
        for method, t in thresholds.items():
            pred = scores >= t
            row = {
                "fold": fold,
                "method": method,
                "threshold": t,
                "hidden_intents": hidden,
                "known_calibration_n": int((calibration & known).sum()),
            }
            for name, mask in [("known", known), ("pseudo_unknown", pseudo), ("true_oos", oos)]:
                audit = ~calibration & mask
                row[name] = {
                    "n": int(audit.sum()),
                    "flagged": int(pred[audit].sum()),
                    "rate": float(pred[audit].mean()) if audit.any() else None,
                }
            audit = ~calibration
            row["audit_ood_f1"] = f1_score((pseudo | oos)[audit], pred[audit])
            results.append(row)
    report = {
        "mode": "detector_only_development",
        "promotion_eligible": False,
        "plan_sha256": sha256_file(PREPARED / "plan.json"),
        "feature_parity_max_abs": parity,
        "limitations": plan["limitations"],
        "results": results,
    }
    write_json(output / "results.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "analyze"])
    parser.add_argument("--features", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runtime/experiments/pseudo-unknown-budget"
    )
    args = parser.parse_args()
    prepare() if args.action == "prepare" else analyze(args.output, args.features)
