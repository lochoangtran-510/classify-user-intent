"""Assemble paired GPU evidence and record an exploratory G1-G5 decision once."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd

from intent_mlops.evaluation.promotion import PromotionEvidence, evaluate_development_policy
from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.simulation.batch_replay import write_json, write_jsonl
from pipelines.run_kaggle_qwen3_stream import DEFAULT_STREAM
from pipelines.run_kaggle_qwen3_v0_eval import PROJECT_ROOT


def assemble_evidence(evaluation: Path, prepared: Path, output: Path) -> Path:
    plan = json.loads((prepared / "evaluation_plan.json").read_text())
    manifests = {}
    predictions = {}
    exclusions = {}
    for role in ("champion", "candidate"):
        bundle = evaluation / f"{role}_evaluation"
        manifest = json.loads((bundle / "evaluation_manifest.json").read_text())
        if manifest["parent_artifact"] != plan["roles"][role]["parent_artifact"]:
            raise ValueError("Paired evaluation used an unexpected adapter")
        if manifest["evaluation_input_sha256"] != plan["roles"][role]["evaluation_input_sha256"]:
            raise ValueError("Paired evaluation input lineage mismatch")
        if manifest["training_performed"] or manifest["gradient_updates"] != 0:
            raise ValueError("Evaluation changed model weights")
        if not manifest["threshold_locked_before_test"]:
            raise ValueError("Threshold was not locked before evaluation")
        if (manifest.get("future_intents_used_for_calibration") is not False
                or manifest.get("evaluation_mode") != "development" or manifest.get("role") != role):
            raise ValueError("Evaluation does not follow the development calibration protocol")
        rows = pd.read_parquet(bundle / "test_predictions.parquet").to_dict("records")
        predictions[role] = {row["source_sample_id"]: row for row in rows}
        if len(predictions[role]) != plan["test_samples"] or len(rows) != plan["test_samples"]:
            raise ValueError("Missing or duplicate paired predictions")
        config = json.loads((bundle / "resolved_evaluation_config.json").read_text())
        calibration = plan["roles"][role].get("known_budget_calibration")
        if calibration is not None:
            from intent_mlops.retraining.pseudo_unknown import budget_threshold

            if config.get("known_budget_calibration") != calibration:
                raise ValueError("Candidate calibration differs from locked plan")
            val = pd.read_parquet(bundle / "validation_predictions.parquet")
            chosen = val[val.source_sample_id.isin(calibration["sample_ids"])]
            if (len(chosen) != len(calibration["sample_ids"]) or
                    chosen.source_sample_id.nunique() != len(chosen) or
                    not chosen.category.eq("known").all()):
                raise ValueError("Invalid candidate calibration population")
            threshold = json.loads((bundle / "threshold.json").read_text())
            expected = budget_threshold(chosen.prototype_distance, calibration["alpha"])
            if threshold["threshold"] != expected or manifest["threshold"] != expected:
                raise ValueError("Candidate threshold fails locked 3% calibration")
        inputs = json.loads(zlib.decompress(base64.b64decode(config["evaluation_inputs"])))
        for name, content in inputs.items():
            if hashlib.sha256(content.encode()).hexdigest() != manifest["evaluation_input_sha256"][name]:
                raise ValueError("Evaluation reference payload was changed")
        references = {row["source_sample_id"]: row for row in
                      (json.loads(line) for line in inputs["test.jsonl"].splitlines())}
        if set(references) != set(predictions[role]):
            raise ValueError("Prediction IDs differ from planned test inputs")
        parent_train = DEFAULT_STREAM.with_name("initial_train_stage0.jsonl")
        if sha256_file(parent_train) != config["data"]["stage0_train_sha256"]:
            raise ValueError("Parent training data changed since the evaluation was prepared")
        training = read_jsonl(parent_train)
        trained_texts = {row["text"].strip().casefold() for row in training}
        trained_ids = {row.get("sample_id", row.get("source_sample_id")) for row in training}
        exclusions[role] = sorted(key for key, row in references.items()
                                  if key in trained_ids or row["text"].strip().casefold() in trained_texts)
        for key, row in predictions[role].items():
            if any(row[field] != references[key][field] for field in
                   ("original_label", "evaluation_slice", "reference_is_ood")):
                raise ValueError("Prediction reference fields differ from planned inputs")
        for key in exclusions[role]:
            del predictions[role][key]
        manifests[role] = manifest
    if set(predictions["champion"]) != set(predictions["candidate"]):
        raise ValueError("Champion and candidate were not evaluated on the same samples")
    slices = {"old": [], "new": [], "ood": []}
    for sample_id, row in predictions["candidate"].items():
        champion = predictions["champion"][sample_id]
        if champion["original_label"] != row["original_label"]:
            raise ValueError("Paired reference labels differ")
        group = row["evaluation_slice"]
        if (group not in slices or champion["evaluation_slice"] != group
                or champion["reference_is_ood"] != row["reference_is_ood"]):
            raise ValueError("Paired evaluation slices or OOD references differ")
        if group == "old":
            slices[group].append({"sample_id": sample_id, "true_label": row["original_label"],
                                  "champion_label": champion["predicted_label"],
                                  "candidate_label": row["predicted_label"]})
        elif group == "new":
            slices[group].append({"sample_id": sample_id, "true_label": row["original_label"],
                                  "candidate_label": row["predicted_label"]})
        else:
            slices[group].append({"sample_id": sample_id, "is_ood": bool(row["reference_is_ood"]),
                                  "champion_score": champion["oos_score"], "candidate_score": row["oos_score"],
                                  "champion_is_ood": bool(champion["is_ood"]),
                                  "candidate_is_ood": bool(row["is_ood"])})
    data = plan["snapshot_manifest"]
    candidate = manifests["candidate"]
    champion = manifests["champion"]
    if output.exists() and any(output.iterdir()):
        raise ValueError("Evidence output already exists; evaluation artifacts are immutable")
    output.mkdir(parents=True, exist_ok=True)
    for group, rows in slices.items():
        write_jsonl(output / f"{group}_predictions.jsonl", rows)
    write_json(output / "manifest.json", {
        "evidence_version": "2.0", "comparison_id": data["comparison_id"],
        "evaluation_mode": "development", "champion_version": data["champion_version"],
        "candidate_version": data["candidate_version"],
        "evaluated_adapter_sha256": candidate["parent_artifact"]["adapter_model_sha256"],
        "post_inference_parent_training_duplicates_excluded": exclusions,
        "pre_inference_training_duplicates_excluded": plan["excluded_train_test_text_duplicates"],
        "expected_schema_version": data["expected_schema_version"],
        "observed_schema_version": data["observed_schema_version"], "schema_valid": True,
        "duplicate_count": 0, "leakage_count": 0,
        "new_intent_train_counts": data["new_intent_train_counts"],
        "new_intent_evaluation_counts": dict(Counter(row["true_label"] for row in slices["new"])),
        "train_evaluation_overlap_count": 0, "old_intents": data["old_intents"],
        "new_intents": data["new_intents"],
        "calibration": {"candidate_threshold": candidate["threshold"], "future_intent_samples": 0,
                        "threshold_locked_before_evaluation": candidate["threshold_locked_before_test"]},
        "serving": {
            "invalid_output_rate": sum(not row["is_valid_output"] for row in predictions["candidate"].values())
            / len(predictions["candidate"]),
            "peak_vram_gb": candidate["hardware"]["peak_reserved_gb_max_per_gpu"],
            "candidate_p95_latency_ms": candidate["serving"]["p95_latency_ms"],
            "champion_p95_latency_ms": champion["serving"]["p95_latency_ms"],
            "model_load_success": candidate["serving"]["model_load_success"],
            "api_smoke_test_passed": candidate["serving"]["api_smoke_test_passed"],
            "latency_scope": candidate["serving"]["latency_scope"],
        },
    })
    PromotionEvidence.load(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=PROJECT_ROOT / "runtime/kaggle/v1-evaluation")
    parser.add_argument("--prepared", type=Path, default=PROJECT_ROOT / "runtime/kaggle/prepared-v1-evaluation")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runtime/promotion/v1-development")
    args = parser.parse_args()
    evidence_dir = assemble_evidence(args.evaluation, args.prepared, args.output / "evidence")
    draft = json.loads((args.prepared / "promotion_draft.json").read_text())
    selected = json.loads((args.prepared / "promotion_selection.json").read_text())["selected"]
    decision = evaluate_development_policy(draft, selected, PromotionEvidence.load(evidence_dir))
    write_json(args.output / "development_policy.json", {"draft": draft, "selected": selected,
                                                         "policy_frozen": False})
    shutil.copy2(args.prepared / "evaluation_plan.json", args.output / "evaluation_plan.json")
    for role in ("champion", "candidate"):
        for name in ("evaluation_manifest.json", "test_metrics.json", "threshold.json"):
            target = args.output / "gpu_evaluation" / role / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.evaluation / f"{role}_evaluation" / name, target)
    detector = args.output / "detector"
    detector.mkdir()
    for name in ("prototype_detector.safetensors", "prototype_labels.json", "threshold.json"):
        shutil.copy2(args.evaluation / "candidate_evaluation" / name, detector / name)
    write_json(args.output / "decision.json", {**decision.to_dict(), "policy_frozen": False})
    print(json.dumps(decision.to_dict(), indent=2))


if __name__ == "__main__":
    main()
