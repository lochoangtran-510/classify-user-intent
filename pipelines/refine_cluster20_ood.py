"""One validation-selected OOD fusion experiment; reused Stage-1 test is diagnostic only."""

import argparse
import json
import runpy
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.simulation.batch_replay import write_json

SOURCE = ROOT / "runtime/kaggle/cluster20-evaluation"
DEFAULT_OUTPUT = ROOT / "runtime/experiments/cluster20-ood-fusion-v1"


def features(frame):
    probability = np.clip(frame.explicit_oos_score.to_numpy(float), 1e-6, 1 - 1e-6)
    return np.column_stack(
        [frame.prototype_distance.to_numpy(float), np.log(probability / (1 - probability))]
    )


def fusion_score(frame, artifact):
    return ((features(frame) - np.array(artifact["mean"])) / np.array(artifact["std"])).max(axis=1)


def calibrate(output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output; do not overwrite a locked experiment")
    output.mkdir(parents=True)
    # Import only trusted repository code, never the downloaded Kaggle scripts.
    template = ROOT / "kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py"
    rendered = output / "calibration_helper.py"
    rendered.write_text(template.read_text().replace("__INTENT_MLOPS_V0_EVAL_CONFIG_JSON__", "{}"))
    helper = runpy.run_path(str(rendered), run_name="calibration_helper")
    path = SOURCE / "candidate_evaluation/validation_predictions.parquet"
    validation = pd.read_parquet(path)
    assert set(validation.category) == {"known", "true_oos"}
    known = validation[validation.category == "known"]
    x = features(known)
    artifact = {
        "method": "max_known_zscore_prototype_logit_oos",
        "mean": x.mean(axis=0).tolist(),
        "std": x.std(axis=0).tolist(),
        "logit_clip": 1e-6,
        "features": ["prototype_distance", "logit_explicit_oos"],
        "evaluation_mode": "development_after_test_diagnosis",
        "validation_sha256": sha256_file(path),
        "adapter_sha256": sha256_file(
            ROOT
            / "runtime/kaggle/qwen3-v1-cluster20-live/qwen3_continual_bundle/adapter/adapter_model.safetensors"
        ),
        "selection_uses_test": False,
        "test_previously_seen": True,
        "family_count": 2,
        "tie_break": "retain_original",
        "max_known_f1_drop": 0.02,
    }
    assert all(value > 0 for value in artifact["std"])
    original = json.loads((SOURCE / "candidate_evaluation/threshold.json").read_text())
    rows = validation.to_dict("records")
    for row, score in zip(rows, fusion_score(validation, artifact), strict=True):
        row["oos_score"] = float(score)
    threshold, metrics, _ = helper["select_ood_threshold"](
        rows, sorted(known.original_label.unique()), artifact["max_known_f1_drop"]
    )
    artifact.update(
        threshold=threshold,
        validation_metrics=metrics,
        original_validation_f1=original["ood_f1"],
        selected=metrics["ood_f1"] > original["ood_f1"] + 1e-12,
        locked_at=datetime.now(UTC).isoformat(),
    )
    write_json(output / "detector.json", artifact)
    print(json.dumps(artifact, indent=2))


def metrics(frame, prediction):
    truth = frame.reference_is_ood.to_numpy(bool)
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[False, True]).ravel()
    groups = {}
    for name, mask in {
        "known": ~truth,
        "true_oos": frame.original_label.eq("oos").to_numpy(),
        "future_intent": truth & frame.original_label.ne("oos").to_numpy(),
    }.items():
        groups[name] = {
            "count": int(mask.sum()),
            "flagged": int(prediction[mask].sum()),
            "missed": int((truth[mask] & ~prediction[mask]).sum()),
        }
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "f1": f1_score(truth, prediction),
        "precision": precision_score(truth, prediction),
        "recall": recall_score(truth, prediction),
        "groups": groups,
    }


def evaluate(output):
    if (output / "diagnostic.json").exists():
        raise ValueError("Diagnostic already exists; do not rerun selection against test")
    artifact = json.loads((output / "detector.json").read_text())
    assert (
        sha256_file(SOURCE / "candidate_evaluation/validation_predictions.parquet")
        == artifact["validation_sha256"]
    )
    tables = {
        role: pd.read_parquet(SOURCE / f"{role}_evaluation/test_predictions.parquet").sort_values(
            "source_sample_id"
        )
        for role in ("champion", "candidate")
    }
    old, new = tables["champion"], tables["candidate"]
    assert old.source_sample_id.tolist() == new.source_sample_id.tolist()
    assert old.reference_is_ood.tolist() == new.reference_is_ood.tolist()
    mask = new.evaluation_slice.eq("ood").to_numpy()
    fused = fusion_score(new, artifact) >= artifact["threshold"]
    result = {
        "test_reuse": "diagnostic_only_not_independent_confirmation",
        "detector_sha256": sha256_file(output / "detector.json"),
        "selected_on_validation": artifact["selected"],
        "promotion_permitted": False,
        "champion": metrics(old[mask], old.is_ood.to_numpy(bool)[mask]),
        "original_candidate": metrics(new[mask], new.is_ood.to_numpy(bool)[mask]),
        "fusion_candidate": metrics(new[mask], fused[mask]),
        "classification": {},
        "test_sha256": {
            role: sha256_file(SOURCE / f"{role}_evaluation/test_predictions.parquet")
            for role in tables
        },
    }
    for group in ("old", "new"):
        part = new.evaluation_slice.eq(group).to_numpy()
        labels = sorted(new.loc[part, "original_label"].unique())
        result["classification"][group] = {
            "original_f1": f1_score(
                new.loc[part, "original_label"],
                new.loc[part, "predicted_label"],
                labels=labels,
                average="macro",
            ),
            "fusion_f1": f1_score(
                new.loc[part, "original_label"],
                np.where(fused[part], "oos", new.loc[part, "known_label"]),
                labels=labels,
                average="macro",
            ),
        }
    failures = new[mask & new.reference_is_ood.to_numpy(bool)].copy()
    failures["original_missed"] = ~failures.is_ood
    failures["fusion_missed"] = ~fused[mask & new.reference_is_ood.to_numpy(bool)]
    result["misses_per_label"] = (
        failures.groupby("original_label")[["original_missed", "fusion_missed"]]
        .sum()
        .to_dict("index")
    )
    write_json(output / "diagnostic.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["calibrate", "evaluate"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    (calibrate if args.action == "calibrate" else evaluate)(args.output)
