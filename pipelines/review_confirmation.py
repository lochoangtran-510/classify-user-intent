"""Prepare and validate a prospective holdout without reusing CLINC as fresh evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from intent_mlops.inference.batch import read_jsonl, sha256_file
from pipelines.audit_review_backlog import ROOT, normalize_text


def known_benchmark_texts(root: Path) -> set[str]:
    raw = json.loads((root / "data/raw/clinc150/data_full.json").read_text())
    return {normalize_text(item[0]) for split in raw.values() for item in split}


def prepare(trial: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError("Confirmation protocol cannot be overwritten")
    experiment = json.loads((trial / "trial.json").read_text())
    protocol = {
        "protocol_id": "review-replay-fresh-confirmation-v1",
        "locked_at_utc": experiment["locked_at_utc"],
        "trial_sha256": sha256_file(trial / "trial.json"),
        "trial_input_sha256": experiment["input_sha256"],
        "scope": "Prospective targeted screening; passing is not production promotion.",
        "status": "AWAITING_NEW_TEXTS_AND_BLIND_HUMAN_LABELS",
        "gpu_submission_allowed_by_this_tool": False,
        "known_intents": experiment["known_intents"],
        "old_intents": experiment["old_intents"],
        "new_intents": experiment["new_intents"],
        "unsupported_intents": experiment["unsupported_intents"],
        "quotas": {
            "share_location": 50,
            "tire_change": 50,
            "other_known": 200,
            "true_oos": 50,
            "unsupported": 50,
        },
        "total_rows": 400,
        "coverage": "Each candidate-known intent and each remaining unsupported intent occurs at least once.",
        "collection": {
            "source_types": ["prospective_user_request", "independent_expert_collection"],
            "blind_labels": True,
            "reject": [
                "Any original CLINC sentence, even with a new ID or changed whitespace/case.",
                "Paraphrases of exposed audit/error examples prepared to fit the intervention.",
                "More than one retained sentence from the same source conversation/group.",
                "Any item used for training, replay, calibration, checkpoint selection or prompt tuning.",
            ],
            "near_duplicate_review": "A separate collector checks provenance and paraphrase leakage; exact-text checks alone cannot establish independence.",
            "ambiguous_items": "Adjudicate before freezing, otherwise exclude and replace within the declared quota.",
        },
        "required_row_fields": [
            "sample_id",
            "text",
            "label",
            "source_type",
            "source_record_id",
            "source_group_id",
            "collected_at_utc",
            "annotator_id",
            "labels_blind_to_model",
            "benchmark_derived",
            "independent_collection_attested",
            "near_duplicate_reviewed",
        ],
        "primary": {
            "metric": "post_rejection_accuracy_on_100_target_pair_examples",
            "minimum_absolute_gain": 0.05,
            "paired_bootstrap_95pct_lower_must_exceed": 0,
            "bootstrap": "10000 paired draws, stratified by the two target labels, seed 20261023",
        },
        "regression_screen": {
            "raw_and_post_rejection_metrics": [
                "old_macro_f1",
                "new_macro_f1",
                "target_pair_accuracy",
            ],
            "maximum_old_or_new_macro_f1_drop": 0.02,
            "maximum_binary_ood_f1_drop": 0.02,
            "maximum_known_fpr_one_sided_wilson95_upper": 0.03,
            "unknown_slices": ["unsupported_intents", "true_oos"],
            "minimum_slice_recall": "treatment point estimate at least control point estimate for each unknown slice",
            "population_claim": "Scores describe this stratified collection profile, not traffic-wide rates or guarantees.",
            "uncertainty": "One or few examples for background intents cannot establish per-intent noninferiority; passing this screen still requires broader promotion evidence.",
        },
        "decision_rule": "The primary and every regression screen must pass. Otherwise retain champion and stop this intervention.",
        "stopping": {
            "paired_training_runs": 2,
            "train_seed": 42,
            "additional_method_or_threshold_search": False,
            "confirmation_rounds": 1,
            "audit_reuse_as_confirmation": False,
            "after_failure": "Record limitation and stop; no additional seed or variant chosen from this holdout.",
        },
        "frozen_artifacts_before_scoring": [
            "source and labels hash",
            "control and treatment adapter hashes",
            "candidate thresholds from historical calibration rule",
            "prediction IDs and code hash",
        ],
        "budget": "Preparation only; collection labor and the two future GPU runs have not been spent or authorized by this file.",
    }
    output.mkdir(parents=True)
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    (output / "intake-template.json").write_text(
        json.dumps(
            {
                "sample_id": "",
                "text": "",
                "label": "",
                "source_type": "",
                "source_record_id": "",
                "source_group_id": "",
                "collected_at_utc": "",
                "annotator_id": "",
                "labels_blind_to_model": True,
                "benchmark_derived": False,
                "independent_collection_attested": False,
                "near_duplicate_reviewed": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    (output / "readiness.json").write_text(
        json.dumps(
            {
                "status": protocol["status"],
                "fresh_holdout_rows": 0,
                "human_review_measurements": 0,
                "training_submitted": False,
                "protocol_sha256": sha256_file(output / "protocol.json"),
            },
            indent=2,
        )
        + "\n"
    )
    return protocol


def validate_rows(rows: list[dict], protocol: dict, excluded: set[str]) -> dict:
    """Validate provenance declarations and exact overlap; cannot prove their truth."""
    known = set(protocol["known_intents"])
    unsupported = set(protocol["unsupported_intents"])
    lock_time = datetime.fromisoformat(protocol["locked_at_utc"])
    ids, texts, groups, source_records = set(), set(), set(), set()
    counts: Counter = Counter()
    labels: Counter = Counter()
    for row in rows:
        missing = [k for k in protocol["required_row_fields"] if k not in row]
        if missing:
            raise ValueError("Missing holdout fields: " + ", ".join(missing))
        for name in [
            "sample_id",
            "text",
            "label",
            "source_record_id",
            "source_group_id",
            "annotator_id",
        ]:
            if not isinstance(row[name], str) or not row[name].strip():
                raise ValueError("Empty holdout field: " + name)
        text = normalize_text(row["text"])
        if text in excluded:
            raise ValueError("Holdout contains previously exposed benchmark or training text")
        if (
            row["sample_id"] in ids
            or text in texts
            or row["source_group_id"] in groups
            or row["source_record_id"] in source_records
        ):
            raise ValueError("Duplicate holdout ID, text, source record or conversation group")
        ids.add(row["sample_id"])
        texts.add(text)
        groups.add(row["source_group_id"])
        source_records.add(row["source_record_id"])
        if row["source_type"] not in protocol["collection"]["source_types"]:
            raise ValueError("Unsupported collection source")
        if (
            row["labels_blind_to_model"] is not True
            or row["benchmark_derived"] is not False
            or row["independent_collection_attested"] is not True
            or row["near_duplicate_reviewed"] is not True
        ):
            raise ValueError("Independent, blind collection declarations are incomplete")
        collected = datetime.fromisoformat(row["collected_at_utc"])
        if collected.tzinfo is None or collected < lock_time:
            raise ValueError("Collection must occur after protocol lock with an explicit timezone")
        label = row["label"]
        if label in {"share_location", "tire_change"}:
            counts[label] += 1
        elif label in known:
            counts["other_known"] += 1
        elif label == "oos":
            counts["true_oos"] += 1
        elif label in unsupported:
            counts["unsupported"] += 1
        else:
            raise ValueError("Label outside the locked taxonomy")
        labels[label] += 1
    if len(rows) != protocol["total_rows"] or dict(counts) != protocol["quotas"]:
        raise ValueError("Fresh holdout does not satisfy the frozen sample quotas")
    if not (known | unsupported) <= set(labels):
        raise ValueError("Fresh holdout does not cover all locked intent labels")
    return {
        "status": "INTAKE_VALIDATED_REQUIRES_PROVENANCE_SIGNOFF",
        "rows": len(rows),
        "counts": dict(counts),
        "label_counts": dict(sorted(labels.items())),
        "exact_overlap_checked": True,
        "independence_proven_by_software": False,
        "labels_used_for_training": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--trial", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("validate")
    check.add_argument("--protocol", type=Path, required=True)
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        p = prepare(args.trial, args.output)
        print(p["status"])
    else:
        if args.output.exists():
            raise FileExistsError("Do not overwrite an intake validation")
        p = json.loads(args.protocol.read_text())
        report = validate_rows(read_jsonl(args.data), p, known_benchmark_texts(ROOT))
        report["protocol_sha256"] = sha256_file(args.protocol)
        report["data_sha256"] = sha256_file(args.data)
        report["label_hash_warning"] = "Seal labels before any model predictions are opened."
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
