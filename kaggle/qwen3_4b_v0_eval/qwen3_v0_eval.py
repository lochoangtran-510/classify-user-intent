"""Evaluation-only Kaggle entrypoint for calibrating the Qwen3 V0 OOD threshold.

The V0 adapter is mounted from the completed training kernel.  This job never
updates model weights.  It selects an OOD threshold using official validation
data, persists that threshold, and only then evaluates the untouched test set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

CONFIG = json.loads(r'''__INTENT_MLOPS_V0_EVAL_CONFIG_JSON__''')
WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
EVAL_INPUT_DIR = WORKING_DIR / "qwen3_v0_ood_calibration_inputs"
BUNDLE_DIR = WORKING_DIR / "qwen3_v0_ood_calibration_bundle"
PARTS_DIR = BUNDLE_DIR / "_prediction_parts"
STREAM_MODE = CONFIG.get("mode") == "stream_inference"
PROMOTION_MODE = CONFIG.get("mode") == "promotion_evaluation"
if STREAM_MODE:
    BUNDLE_DIR = WORKING_DIR / "qwen3_stream_bundle"
    PARTS_DIR = BUNDLE_DIR / "_prediction_parts"
if PROMOTION_MODE:
    BUNDLE_DIR = WORKING_DIR / (CONFIG["role"] + "_evaluation")
    PARTS_DIR = BUNDLE_DIR / "_prediction_parts"


def _find_frozen_detector() -> Path:
    matches = []
    for path in INPUT_ROOT.rglob("prototype_detector.safetensors"):
        root = path.parent
        if all(
            (root / name).is_file() and _sha256(root / name) == expected
            for name, expected in CONFIG["frozen_detector"]["artifact_sha256"].items()
        ):
            matches.append(root)
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one hash-matched frozen prototype bundle")
    return matches[0]


def _prepare_stream_inputs() -> None:
    import base64
    import zlib

    data = zlib.decompress(base64.b64decode(CONFIG["public_stream_zlib_base64"]))
    if hashlib.sha256(data).hexdigest() != CONFIG["public_stream_sha256"]:
        raise RuntimeError("Public stream payload hash mismatch")
    rows = [json.loads(line) for line in data.decode().splitlines()]
    if any(set(row) != {"event_id", "text", "timestamp"} for row in rows):
        raise RuntimeError("Stream payload contains labels or non-public fields")
    EVAL_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_INPUT_DIR / "stream.jsonl").write_bytes(data)
    detector = _find_frozen_detector()
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(detector / "threshold.json", BUNDLE_DIR / "threshold.json")
    shutil.copyfile(_find_parent_bundle() / "label_schema.json", BUNDLE_DIR / "label_schema.json")
    (BUNDLE_DIR / "public_stream.jsonl").write_bytes(data)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "intent-mlops-v0-eval/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())


def _install_evaluation_dependencies() -> None:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "transformers==4.57.1",
            "peft==0.18.1",
            "accelerate==1.10.1",
            "bitsandbytes==0.48.2",
            "pandas",
            "pyarrow",
            *(["fastapi==0.116.1", "httpx==0.28.1"] if PROMOTION_MODE else []),
        ]
    )


def _find_parent_bundle() -> Path:
    """Find and verify the exact V0 adapter mounted through ``kernel_sources``."""
    expected = CONFIG["parent_artifact"]
    matches: list[Path] = []
    for manifest_path in INPUT_ROOT.rglob("training_manifest.json"):
        try:
            manifest = _load_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            continue
        bundle = manifest_path.parent
        required = {
            "manifest_sha256": manifest_path,
            "adapter_config_sha256": bundle / "adapter" / "adapter_config.json",
            "adapter_model_sha256": bundle / "adapter" / "adapter_model.safetensors",
            "label_schema_sha256": bundle / "label_schema.json",
        }
        if not all(path.is_file() for path in required.values()):
            continue
        if manifest.get("model_version") != expected["model_version"]:
            continue
        if manifest.get("base_model_resolved_revision") != expected["base_model_revision"]:
            continue
        if all(_sha256(path) == expected[name] for name, path in required.items()):
            matches.append(bundle)
    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one hash-matched V0 bundle from the parent kernel, "
            f"found {len(matches)} under {INPUT_ROOT}"
        )
    return matches[0]


def _prepare_evaluation_inputs() -> None:
    """Build validation and test splits without reading test predictions or tuning on test."""
    if PROMOTION_MODE:
        import base64
        import zlib

        files = json.loads(zlib.decompress(base64.b64decode(CONFIG["evaluation_inputs"])))
        EVAL_INPUT_DIR.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            if Path(name).name != name:
                raise RuntimeError("Invalid evaluation input path")
            path = EVAL_INPUT_DIR / name
            path.write_text(content, encoding="utf-8")
            if _sha256(path) != CONFIG["evaluation_input_sha256"][name]:
                raise RuntimeError("Evaluation input hash mismatch")
        if CONFIG["role"] == "champion":
            BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
            detector = _find_frozen_detector()
            for name in ("threshold.json", "prototype_detector.safetensors", "prototype_labels.json"):
                shutil.copyfile(detector / name, BUNDLE_DIR / name)
        return
    if bool(CONFIG["calibration"]["include_future_intents"]):
        raise RuntimeError("This protocol forbids future intents in OOD threshold calibration")
    EVAL_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_path = EVAL_INPUT_DIR / "data_full.json"
    domains_path = EVAL_INPUT_DIR / "domains.json"
    _download(CONFIG["data"]["source_url"], source_path)
    _download(CONFIG["data"]["domains_url"], domains_path)
    observed_hashes = {
        "data_full.json": _sha256(source_path),
        "domains.json": _sha256(domains_path),
    }
    if observed_hashes != CONFIG["data"]["source_sha256"]:
        raise RuntimeError(
            "Official CLINC150 source hash mismatch: "
            f"expected={CONFIG['data']['source_sha256']}, observed={observed_hashes}"
        )

    source = _load_json(source_path)
    domains = _load_json(domains_path)
    known_intents = set(CONFIG["data"]["known_intents"])
    if len(known_intents) != 90:
        raise RuntimeError(f"Stage 0 must contain exactly 90 intents, got {len(known_intents)}")
    label_to_domain = {
        label: domain for domain, labels in domains.items() for label in labels
    }

    detector_candidates = CONFIG.get("detector", {}).get(
        "candidates", ["explicit_oos_probability"]
    )
    needs_prototypes = "prototype_cosine_distance" in detector_candidates
    if needs_prototypes:
        per_intent: dict[str, list[dict[str, str]]] = defaultdict(list)
        for index, (text, label) in enumerate(source["train"]):
            per_intent[label].append(
                {
                    "source_sample_id": f"clinc_train_{index:05d}",
                    "text": text,
                    "label": label,
                    "domain": label_to_domain[label],
                }
            )
        oos_train_rows = [
            {
                "source_sample_id": f"clinc_oos_train_{index:03d}",
                "text": text,
                "label": label,
                "domain": "out_of_scope",
            }
            for index, (text, label) in enumerate(source["oos_train"])
        ]
        rng = random.Random(int(CONFIG["data"]["stage0_seed"]))
        for rows in per_intent.values():
            rng.shuffle(rows)
        rng.shuffle(oos_train_rows)
        reconstructed_train: list[dict[str, Any]] = []
        for label in sorted(known_intents):
            reconstructed_train.extend(per_intent[label][:80])
        reconstructed_train.extend(oos_train_rows[:25])
        rng.shuffle(reconstructed_train)
        reconstructed_path = EVAL_INPUT_DIR / "stage0_train_reconstructed.jsonl"
        _write_jsonl(reconstructed_path, reconstructed_train)
        if _sha256(reconstructed_path) != CONFIG["data"]["stage0_train_sha256"]:
            raise RuntimeError("Reconstructed Stage-0 train data does not match V0 lineage")
        prototype_rows = [row for row in reconstructed_train if row["label"] != "oos"]
        if len(prototype_rows) != 7_200:
            raise RuntimeError(
                f"Expected 7,200 known prototype rows, got {len(prototype_rows)}"
            )
        _write_jsonl(EVAL_INPUT_DIR / "prototype_train.jsonl", prototype_rows)

    # Future intents are deliberately excluded from calibration.  This avoids
    # temporal leakage from the later 90 -> 110 -> 130 -> 150 stream stages.
    validation_rows = [
        {
            "source_sample_id": f"clinc_val_{index:05d}",
            "text": text,
            "true_intent": label,
            "expected_label": label,
            "category": "known",
            "origin_stage": "stage0",
            "domain": label_to_domain[label],
        }
        for index, (text, label) in enumerate(source["val"])
        if label in known_intents
    ]
    validation_rows.extend(
        {
            "source_sample_id": f"clinc_oos_val_{index:03d}",
            "text": text,
            "true_intent": "oos",
            "expected_label": "oos",
            "category": "true_oos",
            "origin_stage": "oos",
            "domain": "out_of_scope",
        }
        for index, (text, _label) in enumerate(source["oos_val"])
    )

    test_rows: list[dict[str, Any]] = []
    for index, (text, label) in enumerate(source["test"]):
        is_known = label in known_intents
        test_rows.append(
            {
                "source_sample_id": f"clinc_test_{index:05d}",
                "text": text,
                "true_intent": label,
                "expected_label": label if is_known else "oos",
                "category": "known" if is_known else "future_intent",
                "origin_stage": CONFIG["data"]["intent_to_origin_stage"][label],
                "domain": label_to_domain[label],
            }
        )
    test_rows.extend(
        {
            "source_sample_id": f"clinc_oos_test_{index:04d}",
            "text": text,
            "true_intent": "oos",
            "expected_label": "oos",
            "category": "true_oos",
            "origin_stage": "oos",
            "domain": "out_of_scope",
        }
        for index, (text, _label) in enumerate(source["oos_test"])
    )
    if len(validation_rows) != 1_900 or len(test_rows) != 5_500:
        raise RuntimeError(
            f"Unexpected evaluation counts: validation={len(validation_rows)}, test={len(test_rows)}"
        )
    if any(row["category"] == "future_intent" for row in validation_rows):
        raise RuntimeError("Future intents leaked into threshold calibration")
    _write_jsonl(EVAL_INPUT_DIR / "validation.jsonl", validation_rows)
    _write_jsonl(EVAL_INPUT_DIR / "test.jsonl", test_rows)
    _write_json(EVAL_INPUT_DIR / "resolved_config.json", CONFIG)
    print(
        json.dumps(
            {
                "prepared_evaluation": {
                    "validation": len(validation_rows),
                    "validation_known": 1_800,
                    "validation_true_oos": 100,
                    "validation_future_intents": 0,
                    "prototype_known_train": 7_200 if needs_prototypes else 0,
                    "test": len(test_rows),
                }
            },
            indent=2,
        )
    )


def _macro_f1(
    rows: list[dict[str, Any]], labels: list[str], prediction_field: str = "predicted_label"
) -> float:
    scores: list[float] = []
    for label in labels:
        tp = sum(
            row["expected_label"] == label and row[prediction_field] == label for row in rows
        )
        fp = sum(
            row["expected_label"] != label and row[prediction_field] == label for row in rows
        )
        fn = sum(
            row["expected_label"] == label and row[prediction_field] != label for row in rows
        )
        denominator = 2 * tp + fp + fn
        scores.append((2 * tp / denominator) if denominator else 0.0)
    return sum(scores) / len(scores)


def _binary_ood_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    tp = sum(row["expected_label"] == "oos" and row["predicted_label"] == "oos" for row in rows)
    fp = sum(row["expected_label"] != "oos" and row["predicted_label"] == "oos" for row in rows)
    fn = sum(row["expected_label"] == "oos" and row["predicted_label"] != "oos" for row in rows)
    tn = len(rows) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "ood_precision": precision,
        "ood_recall": recall,
        "ood_f1": f1,
        "ood_false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def _roc_metrics(rows: list[dict[str, Any]]) -> tuple[float, float]:
    positives = sum(row["expected_label"] == "oos" for row in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        raise ValueError("OOD ROC requires both positive and negative rows")
    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[float(row["oos_score"])].append(row)
    tp = fp = 0
    points = [(0.0, 0.0)]
    for score in sorted(grouped, reverse=True):
        for row in grouped[score]:
            if row["expected_label"] == "oos":
                tp += 1
            else:
                fp += 1
        points.append((fp / negatives, tp / positives))
    auroc = sum(
        (right_fpr - left_fpr) * (right_tpr + left_tpr) / 2
        for (left_fpr, left_tpr), (right_fpr, right_tpr) in pairwise(points)
    )
    fpr95_values = [fpr for fpr, tpr in points if tpr >= 0.95]
    return auroc, min(fpr95_values) if fpr95_values else 1.0


def apply_ood_threshold(
    rows: list[dict[str, Any]], threshold: float
) -> list[dict[str, Any]]:
    return [
        {
            **row,
            "predicted_label": "oos"
            if float(row["oos_score"]) >= threshold
            else row["known_label"],
            "is_ood": float(row["oos_score"]) >= threshold,
        }
        for row in rows
    ]


def select_ood_threshold(
    validation_rows: list[dict[str, Any]],
    known_intents: list[str],
    max_known_macro_f1_drop: float,
) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    """Maximize validation OOD F1 while limiting known-intent F1 regression."""
    if any(row.get("category") == "future_intent" for row in validation_rows):
        raise RuntimeError("Future intents cannot participate in threshold selection")
    known_rows = [row for row in validation_rows if row["category"] == "known"]
    baseline_known_f1 = _macro_f1(known_rows, known_intents, "known_label")
    minimum_known_f1 = baseline_known_f1 - max_known_macro_f1_drop
    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in validation_rows:
        grouped[float(row["oos_score"])].append(row)
    scores = sorted(grouped, reverse=True)
    if not scores:
        raise ValueError("cannot calibrate an empty prediction set")

    best: tuple[tuple[float, float, float, float, float], float, dict[str, Any]] | None = None
    feasible_count = 0

    # Begin above the maximum score (no sample is OOD), then sweep score
    # groups from high to low.  Updating confusion counts makes the exact
    # search O(rows + thresholds * labels), instead of repeatedly rescoring
    # every row for every threshold.
    tp_by_label = {label: 0 for label in known_intents}
    fp_by_label = {label: 0 for label in known_intents}
    fn_by_label = {label: 0 for label in known_intents}
    for row in known_rows:
        expected = row["expected_label"]
        predicted = row["known_label"]
        if predicted == expected:
            tp_by_label[expected] += 1
        else:
            fn_by_label[expected] += 1
            if predicted in fp_by_label:
                fp_by_label[predicted] += 1

    ood_total = sum(row["expected_label"] == "oos" for row in validation_rows)
    tp_ood = fp_ood = 0
    fn_ood = ood_total
    tn_ood = len(validation_rows) - ood_total

    def current_known_f1() -> float:
        values = []
        for label in known_intents:
            denominator = (
                2 * tp_by_label[label] + fp_by_label[label] + fn_by_label[label]
            )
            values.append(2 * tp_by_label[label] / denominator if denominator else 0.0)
        return sum(values) / len(values)

    def consider(threshold: float) -> None:
        nonlocal best, feasible_count
        known_f1 = current_known_f1()
        if known_f1 + 1e-12 < minimum_known_f1:
            return
        feasible_count += 1
        precision = tp_ood / (tp_ood + fp_ood) if tp_ood + fp_ood else 0.0
        recall = tp_ood / (tp_ood + fn_ood) if tp_ood + fn_ood else 0.0
        ood_f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        false_positive_rate = fp_ood / (fp_ood + tn_ood) if fp_ood + tn_ood else 0.0
        ood = {
            "ood_precision": precision,
            "ood_recall": recall,
            "ood_f1": ood_f1,
            "ood_false_positive_rate": false_positive_rate,
        }
        key = (
            ood["ood_f1"],
            ood["ood_recall"],
            -ood["ood_false_positive_rate"],
            known_f1,
            threshold,
        )
        candidate_metrics = {
            **ood,
            "known_macro_f1": known_f1,
            "known_macro_f1_drop": baseline_known_f1 - known_f1,
        }
        if best is None or key > best[0]:
            best = (key, threshold, candidate_metrics)

    consider(math.nextafter(scores[0], math.inf))
    for score in scores:
        for row in grouped[score]:
            if row["expected_label"] == "oos":
                tp_ood += 1
                fn_ood -= 1
                continue
            fp_ood += 1
            tn_ood -= 1
            expected = row["expected_label"]
            predicted = row["known_label"]
            if predicted == expected:
                tp_by_label[expected] -= 1
                fn_by_label[expected] += 1
            elif predicted in fp_by_label:
                fp_by_label[predicted] -= 1
        consider(score)
    if best is None:
        raise RuntimeError("No OOD threshold satisfies the known-intent F1 constraint")

    _, threshold, selected = best
    thresholded = apply_ood_threshold(validation_rows, threshold)
    selected.update(
        {
            "threshold": threshold,
            "objective": "maximize_validation_ood_f1",
            "baseline_known_macro_f1": baseline_known_f1,
            "minimum_allowed_known_macro_f1": minimum_known_f1,
            "max_known_macro_f1_drop": max_known_macro_f1_drop,
            "candidate_threshold_count": len(scores) + 1,
            "feasible_threshold_count": feasible_count,
        }
    )
    return threshold, selected, thresholded


DETECTOR_SCORE_FIELDS = {
    "explicit_oos_probability": "explicit_oos_score",
    "prototype_cosine_distance": "prototype_distance",
}


def calibrate_known_budget(rows, plan):
    import numpy as np

    ids = set(plan["sample_ids"])
    if len(ids) != len(plan["sample_ids"]):
        raise ValueError("Duplicate calibration IDs")
    selected = [row for row in rows if row["source_sample_id"] in ids]
    if len(selected) != len(ids) or any(row["category"] != "known" for row in selected):
        raise ValueError("Calibration requires the exact planned known-only split")
    scores = np.sort(np.asarray([row["prototype_distance"] for row in selected], dtype=float))
    alpha = float(plan["alpha"])
    if not len(scores) or not np.isfinite(scores).all() or not 0 < alpha < 1:
        raise ValueError("Invalid known calibration scores/budget")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        raise ValueError("Insufficient calibration samples")
    return float(np.nextafter(scores[rank - 1], np.inf))


def _activate_detector_score(
    rows: list[dict[str, Any]], detector_name: str
) -> list[dict[str, Any]]:
    try:
        score_field = DETECTOR_SCORE_FIELDS[detector_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported OOD detector candidate: {detector_name}") from exc
    activated: list[dict[str, Any]] = []
    for row in rows:
        if score_field not in row:
            raise RuntimeError(
                f"Prediction row is missing {score_field} for {detector_name}"
            )
        activated.append({**row, "oos_score": float(row[score_field])})
    return activated


def select_ood_detector(
    validation_rows: list[dict[str, Any]],
    known_intents: list[str],
    detector_candidates: list[str],
    max_known_macro_f1_drop: float,
) -> tuple[str, float, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Select detector family and threshold using validation data only."""
    if not detector_candidates:
        raise ValueError("At least one OOD detector candidate is required")
    if any(row.get("category") == "future_intent" for row in validation_rows):
        raise RuntimeError("Future intents cannot participate in detector selection")

    comparisons: list[dict[str, Any]] = []
    best: tuple[
        tuple[float, float, float, float, int],
        str,
        float,
        dict[str, Any],
        list[dict[str, Any]],
    ] | None = None
    for candidate_index, detector_name in enumerate(detector_candidates):
        scored_rows = _activate_detector_score(validation_rows, detector_name)
        threshold, selection, thresholded = select_ood_threshold(
            scored_rows, known_intents, max_known_macro_f1_drop
        )
        comparison = {
            "detector_name": detector_name,
            "score_field": DETECTOR_SCORE_FIELDS[detector_name],
            **selection,
        }
        comparisons.append(comparison)
        key = (
            float(selection["ood_f1"]),
            float(selection["ood_recall"]),
            -float(selection["ood_false_positive_rate"]),
            float(selection["known_macro_f1"]),
            -candidate_index,
        )
        if best is None or key > best[0]:
            best = (key, detector_name, threshold, comparison, thresholded)
    if best is None:
        raise RuntimeError("No OOD detector candidate could be selected")
    _, detector_name, threshold, selection, thresholded = best
    return detector_name, threshold, selection, thresholded, comparisons


def _metrics(
    rows: list[dict[str, Any]], known_intents: list[str], threshold: float
) -> dict[str, Any]:
    known_rows = [row for row in rows if row["category"] == "known"]
    true_oos_rows = [row for row in rows if row["category"] == "true_oos"]
    future_rows = [row for row in rows if row["category"] == "future_intent"]
    baseline_known_f1 = _macro_f1(known_rows, known_intents, "known_label")
    known_f1 = _macro_f1(known_rows, known_intents)
    auroc, fpr95 = _roc_metrics(rows)
    result: dict[str, Any] = {
        "sample_count": len(rows),
        "known_count": len(known_rows),
        "ood_count": len(rows) - len(known_rows),
        "threshold": threshold,
        "baseline_known_macro_f1": baseline_known_f1,
        "known_macro_f1": known_f1,
        "known_macro_f1_drop": baseline_known_f1 - known_f1,
        "known_accuracy": sum(row["predicted_label"] == row["expected_label"] for row in known_rows)
        / len(known_rows),
        "macro_f1": _macro_f1(rows, [*known_intents, "oos"]),
        "overall_accuracy": sum(row["predicted_label"] == row["expected_label"] for row in rows)
        / len(rows),
        "ood_auroc": auroc,
        "ood_fpr95": fpr95,
        "invalid_output_rate": sum(not row["is_valid_output"] for row in rows) / len(rows),
        **_binary_ood_metrics(rows),
    }
    result["true_oos_recall"] = (
        sum(row["predicted_label"] == "oos" for row in true_oos_rows) / len(true_oos_rows)
        if true_oos_rows
        else None
    )
    result["future_unknown_recall"] = (
        sum(row["predicted_label"] == "oos" for row in future_rows) / len(future_rows)
        if future_rows
        else None
    )
    return result


def _quality_gate(metrics: dict[str, Any]) -> dict[str, Any]:
    gate = CONFIG["quality_gate"]
    checks = {
        "known_macro_f1": metrics["known_macro_f1"] >= gate["min_known_macro_f1"],
        "known_macro_f1_drop": metrics["known_macro_f1_drop"]
        <= gate["max_known_macro_f1_drop"],
        "ood_f1": metrics["ood_f1"] >= gate["min_ood_f1"],
        "true_oos_recall": metrics["true_oos_recall"] >= gate["min_true_oos_recall"],
        "future_unknown_recall": metrics["future_unknown_recall"]
        >= gate["min_future_unknown_recall"],
        "invalid_output_rate": metrics["invalid_output_rate"]
        <= gate["max_invalid_output_rate"],
    }
    return {
        "accepted": all(checks.values()),
        "checks": checks,
        "thresholds": gate,
        "failed_checks": sorted(name for name, passed in checks.items() if not passed),
    }


def _emit_eval_progress(phase: str, **fields: Any) -> None:
    payload = {"role": CONFIG.get("role", "v0"), "phase": phase, **fields}
    print(f"[PROGRESS] {json.dumps(payload, ensure_ascii=False, sort_keys=True)}", flush=True)


def _launch_workers() -> None:
    import torch

    gpu_count = torch.cuda.device_count()
    device_names = [torch.cuda.get_device_name(idx) for idx in range(gpu_count)] if gpu_count > 0 else []
    _emit_eval_progress("gpu_check", gpus=gpu_count, devices=device_names)
    if not torch.cuda.is_available() or gpu_count < 1:
        raise RuntimeError("Kaggle did not attach a CUDA GPU")
    if bool(CONFIG.get("evaluation", {}).get("require_multi_gpu", False)) and gpu_count < 2:
        raise RuntimeError(
            f"Multi-GPU (2x T4) is required for evaluation, but Kaggle attached {gpu_count} GPU(s)"
        )
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    if gpu_count > 1:
        command = [
            "accelerate",
            "launch",
            "--multi_gpu",
            "--num_processes",
            str(gpu_count),
            "--num_machines",
            "1",
            "--mixed_precision",
            "fp16",
            "--dynamo_backend",
            "no",
            "--main_process_port",
            "29513",
            str(Path(__file__).resolve()),
            "--worker",
        ]
    environment = os.environ.copy()
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(f"Launching evaluation-only on {gpu_count} GPU(s) ({device_names}): {' '.join(command)}", flush=True)
    subprocess.check_call(command, env=environment)


def _worker() -> None:
    import pandas as pd
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from peft import PeftModel
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://", device_id=device)
    is_main = rank == 0

    def barrier() -> None:
        if world_size > 1:
            dist.barrier(device_ids=[local_rank])

    def distributed_max(value: float) -> float:
        if world_size == 1:
            return float(value)
        tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return float(tensor.item())

    parent_bundle = _find_parent_bundle()
    adapter_dir = parent_bundle / "adapter"
    known_intents = list(CONFIG["data"]["known_intents"])
    detector_candidates = list(
        CONFIG.get("detector", {}).get(
            "candidates", ["explicit_oos_probability"]
        )
    )
    unsupported_detectors = set(detector_candidates) - set(DETECTOR_SCORE_FIELDS)
    if unsupported_detectors:
        raise RuntimeError(
            f"Unsupported detector candidates: {sorted(unsupported_detectors)}"
        )
    needs_prototypes = "prototype_cosine_distance" in detector_candidates
    system_prompt = (
        "You are an intent classification model. "
        "Given one user utterance, predict its canonical intent label. "
        "Return exactly one label. "
        "If the utterance is out of scope, return oos. "
        "Output only the label without explanation, JSON, prefix, "
        "punctuation, or additional text."
    )

    def messages(text: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Classify the intent of the following utterance:\n{text.strip()}",
            },
        ]

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["parent_artifact"]["base_model"],
        revision=CONFIG["parent_artifact"]["base_model_revision"],
        quantization_config=quantization,
        device_map={"": local_rank},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    model.eval()
    model.config.use_cache = True
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Evaluation-only invariant failed: a model parameter is trainable")
    allocated_after_load = torch.cuda.memory_allocated(local_rank) / 1024**3
    reserved_after_load = torch.cuda.memory_reserved(local_rank) / 1024**3
    torch.cuda.reset_peak_memory_stats(local_rank)

    dummy_messages = messages("x")
    dummy_prompt = tokenizer.apply_chat_template(
        dummy_messages, tokenize=True, add_generation_prompt=True
    )

    def label_sequence(label: str) -> tuple[int, ...]:
        full = tokenizer.apply_chat_template(
            [*dummy_messages, {"role": "assistant", "content": label}],
            tokenize=True,
            add_generation_prompt=False,
        )
        if full[: len(dummy_prompt)] != dummy_prompt:
            raise RuntimeError(f"Cannot construct constrained token sequence for {label}")
        suffix = full[len(dummy_prompt) :]
        if tokenizer.eos_token_id in suffix:
            suffix = suffix[: suffix.index(tokenizer.eos_token_id) + 1]
        else:
            suffix.append(tokenizer.eos_token_id)
        return tuple(suffix)

    candidate_sequences = {label: label_sequence(label) for label in [*known_intents, "oos"]}
    known_sequences = [candidate_sequences[label] for label in known_intents]
    all_sequences = list(candidate_sequences.values())
    oos_sequence = candidate_sequences["oos"]

    def allowed_next(sequences: list[tuple[int, ...]], prefix: tuple[int, ...]) -> list[int]:
        values = {
            sequence[len(prefix)]
            for sequence in sequences
            if len(sequence) > len(prefix) and sequence[: len(prefix)] == prefix
        }
        return sorted(values) or [tokenizer.eos_token_id]

    def known_constraint(prompt_width: int):
        def constraint(_batch_id: int, input_ids: torch.Tensor) -> list[int]:
            prefix = tuple(int(value) for value in input_ids[prompt_width:].tolist())
            return allowed_next(known_sequences, prefix)

        return constraint

    def prompt_embeddings(batch_rows: list[dict[str, Any]]) -> torch.Tensor:
        prompt_texts = [
            tokenizer.apply_chat_template(
                messages(row["text"]), tokenize=False, add_generation_prompt=True
            )
            for row in batch_rows
        ]
        encoded = tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=int(CONFIG["model"]["max_length"]),
        ).to(device)
        with torch.inference_mode():
            outputs = model(
                **encoded,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        return F.normalize(outputs.hidden_states[-1][:, -1, :].float(), dim=-1)

    def build_prototypes() -> tuple[torch.Tensor | None, float]:
        if not needs_prototypes:
            return None, 0.0
        if STREAM_MODE or (PROMOTION_MODE and CONFIG["role"] == "champion"):
            from safetensors.torch import load_file

            detector = _find_frozen_detector()
            labels = _load_json(detector / "prototype_labels.json")["labels"]
            if labels != known_intents:
                raise RuntimeError("Frozen prototype labels differ from the parent adapter")
            prototypes = load_file(str(detector / "prototype_detector.safetensors"))[
                "prototypes"
            ].to(device=device, dtype=torch.float32)
            return prototypes, 0.0
        rows = _load_jsonl(EVAL_INPUT_DIR / "prototype_train.jsonl")
        local_rows = rows[rank::world_size]
        label_to_index = {label: index for index, label in enumerate(known_intents)}
        hidden_size = int(model.config.hidden_size)
        sums = torch.zeros(
            len(known_intents), hidden_size, dtype=torch.float32, device=device
        )
        counts = torch.zeros(len(known_intents), dtype=torch.int64, device=device)
        batch_size = int(CONFIG["evaluation"]["per_device_batch_size"])
        started = time.time()
        total_batches = max(1, (len(local_rows) + batch_size - 1) // batch_size)
        for batch_idx, offset in enumerate(range(0, len(local_rows), batch_size), start=1):
            batch_rows = local_rows[offset : offset + batch_size]
            embeddings = prompt_embeddings(batch_rows)
            indices = torch.tensor(
                [label_to_index[row["label"]] for row in batch_rows],
                dtype=torch.long,
                device=device,
            )
            sums.index_add_(0, indices, embeddings)
            counts.index_add_(0, indices, torch.ones_like(indices, dtype=torch.int64))
            if is_main and (batch_idx % 10 == 0 or batch_idx == total_batches):
                done_est = min(len(rows), (offset + len(batch_rows)) * world_size)
                _emit_eval_progress(
                    "prototypes",
                    done=done_est,
                    total=len(rows),
                    world_size=world_size,
                    elapsed_s=round(time.time() - started, 1),
                )
        if world_size > 1:
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        expected_per_intent = int(
            CONFIG["detector"]["prototype"]["samples_per_intent"]
        )
        expected_counts = CONFIG.get("prototype_counts", {label: expected_per_intent for label in known_intents})
        if counts.tolist() != [expected_counts[label] for label in known_intents]:
            raise RuntimeError(f"Unexpected prototype counts: {counts.tolist()}")
        prototypes = F.normalize(sums / counts[:, None].float(), dim=-1)
        duration = distributed_max(time.time() - started)
        if is_main:
            BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
            save_file(
                {"prototypes": prototypes.half().cpu().contiguous()},
                BUNDLE_DIR / "prototype_detector.safetensors",
                metadata={
                    "pooling": CONFIG["detector"]["prototype"]["pooling"],
                    "source": CONFIG["detector"]["prototype"]["source"],
                },
            )
            _write_json(
                BUNDLE_DIR / "prototype_labels.json",
                {
                    "labels": known_intents,
                    "samples_per_intent": expected_per_intent,
                    "sample_counts": expected_counts,
                    "source": CONFIG["detector"]["prototype"]["source"],
                    "pooling": CONFIG["detector"]["prototype"]["pooling"],
                    "future_intent_samples": 0,
                },
            )
        barrier()
        return prototypes, duration

    prototypes, prototype_build_time = build_prototypes()

    def constrained_oos_probability(
        prompt_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[list[float], torch.Tensor | None]:
        batch_size, prompt_width = prompt_ids.shape
        forced = torch.tensor(
            oos_sequence[:-1], dtype=torch.long, device=prompt_ids.device
        ).repeat(batch_size, 1)
        forced_attention = torch.ones_like(forced)
        combined_ids = torch.cat([prompt_ids, forced], dim=1)
        combined_attention = torch.cat([attention_mask, forced_attention], dim=1)
        outputs = model(
            input_ids=combined_ids,
            attention_mask=combined_attention,
            position_ids=(combined_attention.cumsum(dim=-1) - 1).clamp_min(0),
            output_hidden_states=needs_prototypes,
            use_cache=False,
            return_dict=True,
        )
        logits = outputs.logits
        log_probabilities = torch.zeros(batch_size, device=prompt_ids.device)
        for token_index, target_token in enumerate(oos_sequence):
            candidates = allowed_next(all_sequences, oos_sequence[:token_index])
            branch_logits = logits[:, prompt_width - 1 + token_index, candidates]
            target_position = candidates.index(target_token)
            log_probabilities += torch.log_softmax(branch_logits.float(), dim=-1)[
                :, target_position
            ]
        scores = [
            float(math.exp(max(-60.0, value))) for value in log_probabilities.tolist()
        ]
        embeddings = (
            F.normalize(
                outputs.hidden_states[-1][:, prompt_width - 1, :].float(), dim=-1
            )
            if needs_prototypes
            else None
        )
        return scores, embeddings

    def predict_split(split: str) -> float:
        rows = _load_jsonl(EVAL_INPUT_DIR / f"{split}.jsonl")
        local_rows = rows[rank::world_size]
        batch_size = int(CONFIG["evaluation"]["per_device_batch_size"])
        if split == "serving":
            batch_size = 1
        predictions: list[dict[str, Any]] = []
        started = time.time()
        total_batches = max(1, (len(local_rows) + batch_size - 1) // batch_size)
        for batch_idx, offset in enumerate(range(0, len(local_rows), batch_size), start=1):
            torch.cuda.synchronize(local_rank)
            batch_started = time.perf_counter()
            batch_rows = local_rows[offset : offset + batch_size]
            prompt_texts = [
                tokenizer.apply_chat_template(
                    messages(row["text"]), tokenize=False, add_generation_prompt=True
                )
                for row in batch_rows
            ]
            encoded = tokenizer(
                prompt_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(CONFIG["model"]["max_length"]),
            ).to(device)
            prompt_width = encoded.input_ids.shape[1]
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=max(len(sequence) for sequence in known_sequences),
                    do_sample=False,
                    prefix_allowed_tokens_fn=known_constraint(prompt_width),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                explicit_oos_scores, embeddings = constrained_oos_probability(
                    encoded.input_ids, encoded.attention_mask
                )
                if needs_prototypes:
                    if prototypes is None or embeddings is None:
                        raise RuntimeError("Prototype detector was not initialized")
                    similarities = embeddings @ prototypes.T
                    nearest_similarity, nearest_index = similarities.max(dim=-1)
                    prototype_distances = (
                        1.0 - nearest_similarity.clamp(min=-1.0, max=1.0)
                    ).tolist()
                    prototype_labels = [
                        known_intents[index] for index in nearest_index.tolist()
                    ]
                else:
                    prototype_distances = [None] * len(batch_rows)
                    prototype_labels = [None] * len(batch_rows)
            completions = tokenizer.batch_decode(
                generated[:, prompt_width:], skip_special_tokens=True
            )
            torch.cuda.synchronize(local_rank)
            batch_latency_ms = (time.perf_counter() - batch_started) * 1000
            for row, completion, explicit_oos_score, prototype_distance, prototype_label in zip(
                batch_rows,
                completions,
                explicit_oos_scores,
                prototype_distances,
                prototype_labels,
                strict=True,
            ):
                known_label = completion.strip()
                predictions.append(
                    {
                        **row,
                        "known_label": known_label
                        if known_label in known_intents
                        else "__invalid__",
                        "is_valid_output": known_label in known_intents,
                        "explicit_oos_score": explicit_oos_score,
                        **(
                            {
                                "prototype_distance": float(prototype_distance),
                                "prototype_label": prototype_label,
                            }
                            if prototype_distance is not None
                            else {}
                        ),
                        "rank": rank,
                        **({"inference_latency_ms": batch_latency_ms} if split == "serving" else {}),
                    }
                )
            if is_main and (batch_idx % 10 == 0 or batch_idx == total_batches):
                done_est = min(len(rows), (offset + len(batch_rows)) * world_size)
                _emit_eval_progress(
                    f"eval_{split}",
                    done=done_est,
                    total=len(rows),
                    world_size=world_size,
                    elapsed_s=round(time.time() - started, 1),
                )
        duration = distributed_max(time.time() - started)
        PARTS_DIR.mkdir(parents=True, exist_ok=True)
        _write_jsonl(PARTS_DIR / f"{split}-rank-{rank:02d}.jsonl", predictions)
        barrier()
        return duration

    if STREAM_MODE:
        stream_time = predict_split("stream")
        peak_vram = distributed_max(torch.cuda.max_memory_allocated(local_rank) / 1024**3)
        if is_main:
            rows = []
            for path in sorted(PARTS_DIR.glob("stream-rank-*.jsonl")):
                rows.extend(_load_jsonl(path))
            by_id = {row["event_id"]: row for row in rows}
            public = _load_jsonl(BUNDLE_DIR / "public_stream.jsonl")
            if len(by_id) != len(public) or len(rows) != len(public):
                raise RuntimeError("Incomplete or duplicate stream predictions")
            predictions = []
            for event in public:
                row = by_id[event["event_id"]]
                if not row["is_valid_output"]:
                    raise RuntimeError("Invalid generated label in stream batch")
                predictions.append({
                    "event_id": event["event_id"], "known_label": row["known_label"],
                    "explicit_oos_score": row["explicit_oos_score"],
                    "ood_score": row["prototype_distance"],
                })
            _write_jsonl(BUNDLE_DIR / "predictions.jsonl", predictions)
            _write_json(BUNDLE_DIR / "stream_manifest.json", {
                "manifest_version": "1.0", "model_version": CONFIG["run"]["model_version"],
                "schema_version": CONFIG["data"]["schema_version"],
                "intent_to_domain": CONFIG["data"]["intent_to_domain"],
                "training_performed": False, "gradient_updates": 0,
                "threshold_recalibrated": False, "oracle_accessed": False,
                "confidence_kind": "known_scope_probability",
                "parent_artifact": CONFIG["parent_artifact"],
                "frozen_detector": CONFIG["frozen_detector"],
                "sample_count": len(predictions), "inference_time_sec": stream_time,
                "world_size": world_size, "peak_vram_gb": peak_vram,
                "artifact_sha256": {
                    name: _sha256(BUNDLE_DIR / name) for name in (
                        "predictions.jsonl", "public_stream.jsonl", "threshold.json",
                        "label_schema.json",
                    )
                },
            })
            shutil.rmtree(PARTS_DIR)
        barrier()
        if world_size > 1:
            dist.destroy_process_group()
        return

    validation_time = predict_split("validation")
    if is_main:
        validation_predictions: list[dict[str, Any]] = []
        for path in sorted(PARTS_DIR.glob("validation-rank-*.jsonl")):
            validation_predictions.extend(_load_jsonl(path))
        validation_predictions.sort(key=lambda row: row["source_sample_id"])
        if len(validation_predictions) != CONFIG.get("validation_samples", 1900):
            raise RuntimeError(
                f"Expected 1,900 validation predictions, got {len(validation_predictions)}"
            )
        if PROMOTION_MODE and CONFIG["role"] == "champion":
            selection = _load_json(BUNDLE_DIR / "threshold.json")
            detector_name = selection["detector_name"]
            threshold = selection["threshold"]
            comparisons = selection["candidate_comparisons"]
            thresholded_validation = apply_ood_threshold(
                _activate_detector_score(validation_predictions, detector_name), threshold
            )
        elif CONFIG.get("known_budget_calibration"):
            detector_name = "prototype_cosine_distance"
            threshold = calibrate_known_budget(validation_predictions, CONFIG["known_budget_calibration"])
            selection = {"threshold": threshold, "calibration_method": "known_budget_quantile",
                         "calibration_plan": CONFIG["known_budget_calibration"]}
            comparisons = []
            thresholded_validation = apply_ood_threshold(
                _activate_detector_score(validation_predictions, detector_name), threshold)
        else:
            detector_name, threshold, selection, thresholded_validation, comparisons = select_ood_detector(
            validation_predictions,
            known_intents,
            detector_candidates,
            float(CONFIG["calibration"]["max_known_macro_f1_drop"]),
            )
        locked_at = datetime.now(UTC).isoformat()
        threshold_artifact = {
            **selection,
            "detector_name": detector_name,
            "score_field": DETECTOR_SCORE_FIELDS[detector_name],
            "candidate_comparisons": comparisons,
            "locked_at": locked_at,
            "selection_split": "official_validation_known_plus_true_oos",
            "selection_samples": len(validation_predictions),
            "selection_known_samples": sum(row["category"] == "known" for row in validation_predictions),
            "selection_true_oos_samples": sum(row["category"] == "true_oos" for row in validation_predictions),
            "selection_future_intent_samples": 0,
            "test_accessed_before_lock": False,
        }
        if CONFIG.get("known_budget_calibration"):
            threshold_artifact.update(selection_split="known_validation_hash_half",
                                      selection_samples=len(CONFIG["known_budget_calibration"]["sample_ids"]),
                                      selection_known_samples=len(CONFIG["known_budget_calibration"]["sample_ids"]),
                                      selection_true_oos_samples=0)
        if PROMOTION_MODE and CONFIG["role"] == "champion":
            threshold_artifact = selection
        _write_json(BUNDLE_DIR / "threshold.json", threshold_artifact)
        validation_metrics = _metrics(
            thresholded_validation, known_intents, threshold
        )
        validation_metrics["detector_name"] = detector_name
        _write_json(BUNDLE_DIR / "validation_metrics.json", validation_metrics)
        pd.DataFrame(thresholded_validation).to_parquet(
            BUNDLE_DIR / "validation_predictions.parquet", index=False
        )
        print(json.dumps({"locked_threshold": threshold_artifact}, indent=2))
    barrier()

    # The test phase cannot start until rank 0 has persisted the frozen threshold.
    threshold_path = BUNDLE_DIR / "threshold.json"
    if not threshold_path.is_file():
        raise RuntimeError("Test evaluation attempted before the OOD threshold was locked")
    threshold_config = _load_json(threshold_path)
    threshold = float(threshold_config["threshold"])
    detector_name = str(threshold_config["detector_name"])
    test_started_at = datetime.now(UTC).isoformat()
    test_time = predict_split("test")
    if PROMOTION_MODE:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        serving_app = FastAPI()

        @serving_app.post("/predict")
        def serving_predict(request: dict) -> dict:
            torch.cuda.set_device(local_rank)
            prompt = tokenizer.apply_chat_template(
                messages(request["text"]), tokenize=False, add_generation_prompt=True
            )
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True,
                                max_length=int(CONFIG["model"]["max_length"])).to(device)
            width = encoded.input_ids.shape[1]
            with torch.inference_mode():
                generated = model.generate(
                    **encoded, max_new_tokens=max(map(len, known_sequences)), do_sample=False,
                    prefix_allowed_tokens_fn=known_constraint(width),
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
                _, embeddings = constrained_oos_probability(encoded.input_ids, encoded.attention_mask)
                score = float((1 - (embeddings @ prototypes.T).max().clamp(-1, 1)).item())
            label = tokenizer.decode(generated[0, width:], skip_special_tokens=True).strip()
            return {"intent": label, "ood_score": score, "ood": score >= threshold,
                    "model_version": CONFIG["run"]["model_version"]}

        serving_rows = _load_jsonl(EVAL_INPUT_DIR / "serving.jsonl")[rank::world_size]
        serving_results = []
        with TestClient(serving_app) as client:
            for row in serving_rows:
                torch.cuda.synchronize(local_rank)
                start = time.perf_counter()
                response = client.post("/predict", json={"text": row["text"]})
                torch.cuda.synchronize(local_rank)
                duration = (time.perf_counter() - start) * 1000
                body = response.json()
                serving_results.append({
                    "inference_latency_ms": duration,
                    "passed": response.status_code == 200 and body.get("intent") in known_intents
                    and body.get("model_version") == CONFIG["run"]["model_version"]
                    and math.isfinite(float(body.get("ood_score", float("nan")))),
                })
        _write_jsonl(PARTS_DIR / f"serving-rank-{rank:02d}.jsonl", serving_results)
        barrier()
    hardware = {
        "world_size": world_size,
        "gpu_name": torch.cuda.get_device_name(0),
        "allocated_after_load_gb_max_per_gpu": distributed_max(allocated_after_load),
        "reserved_after_load_gb_max_per_gpu": distributed_max(reserved_after_load),
        "peak_allocated_gb_max_per_gpu": distributed_max(
            torch.cuda.max_memory_allocated(local_rank) / 1024**3
        ),
        "peak_reserved_gb_max_per_gpu": distributed_max(
            torch.cuda.max_memory_reserved(local_rank) / 1024**3
        ),
    }

    if is_main:
        test_predictions: list[dict[str, Any]] = []
        for path in sorted(PARTS_DIR.glob("test-rank-*.jsonl")):
            test_predictions.extend(_load_jsonl(path))
        test_predictions.sort(key=lambda row: row["source_sample_id"])
        if len(test_predictions) != CONFIG.get("test_samples", 5500):
            raise RuntimeError(f"Expected 5,500 test predictions, got {len(test_predictions)}")
        selected_test_predictions = _activate_detector_score(
            test_predictions, detector_name
        )
        thresholded_test = apply_ood_threshold(selected_test_predictions, threshold)
        test_metrics = _metrics(thresholded_test, known_intents, threshold)
        test_metrics["detector_name"] = detector_name
        quality_gate = (_quality_gate(test_metrics) if not PROMOTION_MODE else
                        {"status": "pending_local_paired_promotion_evaluation"})
        _write_json(BUNDLE_DIR / "test_metrics.json", test_metrics)
        _write_json(BUNDLE_DIR / "quality_gate.json", quality_gate)
        pd.DataFrame(thresholded_test).to_parquet(
            BUNDLE_DIR / "test_predictions.parquet", index=False
        )
        manifest = {
            "run_id": CONFIG["run"]["run_id"],
            "evaluation_version": CONFIG["run"]["evaluation_version"],
            "model_version": CONFIG["run"]["model_version"],
            "stage": CONFIG["run"]["stage"],
            "parent_kernel": CONFIG["parent_artifact"]["kernel_ref"],
            "parent_artifact": CONFIG["parent_artifact"],
            "base_model": CONFIG["parent_artifact"]["base_model"],
            "base_model_resolved_revision": CONFIG["parent_artifact"][
                "base_model_revision"
            ],
            "training_performed": False,
            "gradient_updates": 0,
            "all_parameters_frozen": True,
            "calibration_split": _load_json(threshold_path).get("selection_split", "official_validation_known_plus_true_oos"),
            "future_intents_used_for_calibration": False,
            "threshold_locked_before_test": True,
            "threshold_locked_at": _load_json(threshold_path)["locked_at"],
            "test_started_at": test_started_at,
            "threshold": threshold,
            "detector_name": detector_name,
            "detector_candidates": detector_candidates,
            "prototype_build_time_sec": prototype_build_time,
            "prototype_known_train_samples": sum(CONFIG.get("prototype_counts", {}).values())
            if PROMOTION_MODE else (7200 if needs_prototypes else 0),
            "prototype_future_intent_samples": 0,
            "validation_samples": CONFIG.get("validation_samples", 1900),
            "test_samples": CONFIG.get("test_samples", 5500),
            "validation_inference_time_sec": validation_time,
            "test_inference_time_sec": test_time,
            "source_sha256": CONFIG["data"]["source_sha256"],
            "hardware": hardware,
            "library_versions": {
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "peft": __import__("peft").__version__,
                "accelerate": __import__("accelerate").__version__,
                "bitsandbytes": __import__("bitsandbytes").__version__,
            },
        }
        if needs_prototypes:
            manifest["prototype_artifact"] = {
                "prototype_detector_sha256": _sha256(
                    BUNDLE_DIR / "prototype_detector.safetensors"
                ),
                "prototype_labels_sha256": _sha256(
                    BUNDLE_DIR / "prototype_labels.json"
                ),
                "stage0_train_sha256": CONFIG["data"]["stage0_train_sha256"],
            }
        if PROMOTION_MODE:
            latencies = []
            smoke_results = []
            for path in sorted(PARTS_DIR.glob("serving-rank-*.jsonl")):
                # Exclude three warm-up calls on each GPU.
                rows = _load_jsonl(path)
                smoke_results.extend(rows)
                latencies.extend(row["inference_latency_ms"] for row in rows[3:])
            import numpy as np

            manifest["serving"] = {
                "p95_latency_ms": float(np.quantile(latencies, 0.95)),
                "latency_scope": "in_process_fastapi_predict",
                "latency_samples": len(latencies), "model_load_success": True,
                "api_smoke_test_passed": all(row["passed"] for row in smoke_results),
                "api_smoke_test_status": "executed_with_loaded_adapter",
            }
            manifest["evaluation_mode"] = "development"
            manifest["role"] = CONFIG["role"]
            manifest["evaluation_input_sha256"] = CONFIG["evaluation_input_sha256"]
        _write_json(BUNDLE_DIR / "evaluation_manifest.json", manifest)
        _write_json(BUNDLE_DIR / "resolved_evaluation_config.json", CONFIG)
        shutil.rmtree(PARTS_DIR)
        print(
            json.dumps(
                {
                    "bundle": str(BUNDLE_DIR),
                    "threshold": threshold,
                    "detector_name": detector_name,
                    "test_metrics": test_metrics,
                    "quality_gate": quality_gate,
                },
                indent=2,
            )
        )
    barrier()
    if world_size > 1:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        _worker()
        return
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    _install_evaluation_dependencies()
    parent_bundle = _find_parent_bundle()
    print(f"Verified parent V0 bundle: {parent_bundle}")
    if STREAM_MODE:
        _prepare_stream_inputs()
        _launch_workers()
        if not (BUNDLE_DIR / "stream_manifest.json").is_file():
            raise RuntimeError("Stream worker did not produce a manifest")
        print(f"Frozen V0 stream inference complete: {BUNDLE_DIR}")
        return
    _prepare_evaluation_inputs()
    _launch_workers()
    required = (
        "threshold.json",
        "validation_metrics.json",
        "validation_predictions.parquet",
        "test_metrics.json",
        "test_predictions.parquet",
        "quality_gate.json",
        "evaluation_manifest.json",
    )
    if not (PROMOTION_MODE and CONFIG["role"] == "champion") and "prototype_cosine_distance" in CONFIG.get("detector", {}).get(
        "candidates", []
    ):
        required = (*required, "prototype_detector.safetensors", "prototype_labels.json")
    missing = [name for name in required if not (BUNDLE_DIR / name).is_file()]
    if missing:
        raise RuntimeError(f"Evaluation workers finished with missing outputs: {missing}")
    print(f"Kaggle V0 OOD calibration complete: {BUNDLE_DIR}")


if __name__ == "__main__":
    main()
