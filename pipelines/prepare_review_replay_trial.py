"""Prepare one research-only replay intervention and review-pilot tasks; no GPU."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.retraining.review_replay import replace_one_reviewed_example
from intent_mlops.simulation.continuation import load_lock
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot
from pipelines.audit_review_backlog import BASE, DATA, ROOT, audit, jsonl_bytes, normalize_text


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def make_pilot(bundle: dict, output: Path) -> dict:
    """Forty unique historical discovery tasks; ground truth stays outside UI input."""
    result, reviews = bundle["result"], bundle["reviews"]
    events = {r["event_id"]: r for r in bundle["public"]}
    corrections = {r["sample_id"]: r for r in result["corrections"]}
    current_errors = [
        r
        for r in result["corrections"]
        if r["current_champion_at_arrival"] and r["stratum"] == "DISCOVERY"
    ]
    selected = list(current_errors)
    seen = {normalize_text(r["text"]) for r in selected}
    others = [
        r
        for r in reviews
        if r["stratum"] == "DISCOVERY"
        and r["result"] == "EXISTING_INTENT"
        and r["sample_id"] not in corrections
        and r["source_model_version"] == result["champion"]
    ]
    rng = random.Random(20261023)
    rng.shuffle(others)
    for r in others:
        text = events[r["sample_id"]]["text"]
        if normalize_text(text) not in seen:
            selected.append({**r, "text": text})
            seen.add(normalize_text(text))
        if len(selected) == 40:
            break
    if len(selected) != 40:
        raise ValueError("Pilot needs forty unique discovery tasks")
    # Balance condition counts separately for 10 incorrect and 30 correct suggestions.
    assignments = {}
    for incorrect in [True, False]:
        group = [r for r in selected if (r["predicted_label"] != r["resolved_label"]) == incorrect]
        rng.shuffle(group)
        for i, r in enumerate(group):
            assignments[r["sample_id"]] = "assisted" if i % 2 == 0 else "blind"
    rng.shuffle(selected)
    pool = bundle["pool"]
    tasks, references = [], []
    for r in selected:
        task_id = "review-" + r["sample_id"]
        suggestion = r["predicted_label"]
        examples = [x for x in pool if x["label"] == suggestion][:3]
        tasks.append(
            {
                "task_id": task_id,
                "text": r["text"],
                "condition": assignments[r["sample_id"]],
                "suggested_label": suggestion,
                "examples": [{"text": x["text"], "label": x["label"]} for x in examples],
            }
        )
        references.append(
            {
                "task_id": task_id,
                "reference_label": r["resolved_label"],
                "reference_source": "historical_delayed_clinc_oracle",
                "suggested_label": suggestion,
            }
        )
    output.mkdir()
    (output / "tasks.jsonl").write_bytes(jsonl_bytes(tasks))
    (output / "reference_labels.jsonl").write_bytes(jsonl_bytes(references))
    labels = sorted({r["label"] for r in pool if r["label"] != "oos"})
    write_json(output / "labels.json", {"labels": labels})
    info = {
        "task_count": len(tasks),
        "unique_texts": len(seen),
        "condition_counts": dict(Counter(t["condition"] for t in tasks)),
        "incorrect_suggestions_per_condition": dict(
            Counter(
                assignments[r["sample_id"]]
                for r in selected
                if r["predicted_label"] != r["resolved_label"]
            )
        ),
        "sampling": "10 current-champion discovery corrections plus 30 correct unique discovery tasks",
        "measured_human_sessions": 0,
        "interpretation": "Historical diagnostic workload; not representative of production traffic; no autoaccept evaluation.",
        "reviewer_instructions": "Use the ambiguous option when text lacks enough context. Pause the timer when leaving the task.",
    }
    write_json(output / "design.json", info)
    return info


def prepare(output: Path) -> dict:
    if output.exists():
        raise FileExistsError("Use a new output directory")
    bundle = audit(ROOT)
    result = bundle["result"]
    cycle = bundle["cycles"][-1]
    correction = next(r for r in result["corrections"] if r["sample_id"] == "evt_004417")
    share_pool = [r for r in cycle["parent_pool"] if r["label"] == "share_location"]
    if len(share_pool) != 16 or any("tow" in r["text"].casefold() for r in share_pool):
        raise ValueError("Declared missing tow-truck context no longer matches the source pool")
    excluded = {
        normalize_text(r["text"])
        for name in ["validation_pool.jsonl", "test_pool.jsonl"]
        for r in read_jsonl(ROOT / DATA / name)
    }
    excluded |= {
        normalize_text(r["text"])
        for r in bundle["public"]
        if any(
            v["sample_id"] == r["event_id"] and v["stratum"] == "RANDOM_AUDIT"
            for v in bundle["reviews"]
        )
    }
    variant, change = replace_one_reviewed_example(
        cycle["replay"],
        correction,
        cutoff=cycle["sequence"],
        old_intents=set(cycle["old_intents"]),
        excluded_texts=excluded,
    )
    lock = load_lock(ROOT / "configs/full_stream_continuation_lock.json", ROOT)
    protocol = lock["protocol"]
    state = json.loads((ROOT / BASE / "remote-state.json").read_text())
    session = ROOT / BASE / "remote/sessions/auto-3b0d05b11361475d"
    trigger = json.loads((session / "summary.json").read_text())["first_retrain_request"][
        "decision"
    ]
    manifest = json.loads((session / "snapshot/promotion_data_manifest.json").read_text())
    with tempfile.TemporaryDirectory(prefix="review-replay-trial-") as temp:
        stage = Path(temp)
        control = stage / "control"
        build_continual_training_snapshot(
            output_dir=control,
            champion_schema=json.loads((ROOT / BASE / "champion/label_schema.json").read_text()),
            parent_model=state["active_transition"]["parent_model"],
            confirmed_new_rows=cycle["train"],
            old_training_rows=cycle["parent_pool"],
            validation_pool=read_jsonl(ROOT / DATA / "validation_pool.jsonl"),
            training_policy=protocol["training"],
            config=SnapshotConfig(
                candidate_version=manifest["candidate_version"],
                data_version=trigger["output"]["dataset_version_to_build"],
                schema_version=manifest["expected_schema_version"],
                min_train_samples_per_new_intent=manifest["min_train_samples_per_new_intent"],
                min_total_new_train_samples=manifest["min_total_new_train_samples"],
                replay_per_old_intent=manifest["replay_per_old_intent"],
                replay_oos_samples=protocol["training"]["data"]["replay_oos_samples"],
                min_validation_samples_per_new_intent=protocol["retrain"]["data_gate"][
                    "min_validation_samples_per_new_intent"
                ],
                seed=protocol["review"]["seed"],
            ),
        )
        for name, digest in manifest["artifact_sha256"].items():
            if sha256_file(control / name) != digest:
                raise ValueError(f"Full reconstructed control differs from historical {name}")
        treatment = stage / "treatment"
        shutil.copytree(control, treatment)
        (treatment / "replay.jsonl").write_bytes(jsonl_bytes(variant))
        treatment_manifest = json.loads((treatment / "promotion_data_manifest.json").read_text())
        treatment_manifest["artifact_sha256"]["replay.jsonl"] = sha256_file(
            treatment / "replay.jsonl"
        )
        write_json(treatment / "promotion_data_manifest.json", treatment_manifest)
        shutil.copytree(stage, output)
    known = set(cycle["old_intents"]) | set(cycle["new_counts"])
    all_intents = {r["resolved_label"] for r in bundle["reviews"] if r["result"] != "TRUE_OOS"}
    plan = {
        "experiment_id": "review-replay-one-example-v1",
        "client_lock_date": "2026-10-23",
        "locked_at_utc": datetime.now(UTC).isoformat(),
        "status": "PREPARED_AWAITING_FRESH_HOLDOUT_AND_TRAIN_BUDGET",
        "execution_allowed": False,
        "gpu_jobs_submitted": 0,
        "research_only": True,
        "automatic_promotion": False,
        "hypothesis": "A released share_location correction involving a tow-truck recipient may reduce confusion with tire_change; causal benefit is unproven.",
        "evidence": {
            "review_id": correction["sample_id"],
            "text": correction["text"],
            "confirmed_label": correction["resolved_label"],
            "raw_champion_label": correction["predicted_label"],
            "champion_rejected": correction["is_ood"],
            "review_release_sequence": correction["released_at_sequence"],
            "historical_training_cutoff": cycle["sequence"],
            "share_location_parent_pool_count": len(share_pool),
            "share_location_parent_pool_tow_mentions": 0,
            "scope": "One concrete context absent from the 16 reviewed parent-pool examples, not proof that all share_location errors are data failures.",
        },
        "change": change,
        "constant": {
            "parent_model": result["champion"],
            "new_train_samples": len(cycle["train"]),
            "new_intents": sorted(cycle["new_counts"]),
            "replay_rows": len(cycle["replay"]),
            "replay_counts": dict(Counter(r["label"] for r in cycle["replay"])),
            "loss": "historical completion-only CE",
            "detector": "prototype cosine",
            "calibration": protocol["candidate_calibration"],
            "training_config_sha256": sha256_file(output / "control/training_config.yaml"),
            "all_effective_training_settings": "identical between paired arms",
            "checkpoint_selection": "historical rule, not fresh holdout",
        },
        "distinct_run_identifiers_required_before_any_future_submission": True,
        "historical_candidate_identifiers_in_inputs": "kept for exact reconstruction only; do not register or submit these folders directly",
        "validation_status": "historical development only; not an independent final holdout",
        "known_intents": sorted(known),
        "old_intents": sorted(cycle["old_intents"]),
        "new_intents": sorted(cycle["new_counts"]),
        "unsupported_intents": sorted(all_intents - known),
        "input_sha256": {
            f"{arm}/{p.name}": sha256_file(p)
            for arm in ["control", "treatment"]
            for p in sorted((output / arm).iterdir())
        },
        "audit_source_sha256": result["source_sha256"],
    }
    write_json(output / "trial.json", plan)
    pilot = make_pilot(bundle, output / "review-pilot")
    write_json(
        output / "preparation-summary.json",
        {
            "changed_replay_rows": 1,
            "new_training_rows": len(cycle["train"]),
            "replay_rows": len(cycle["replay"]),
            "control_original_six_input_hashes_verified": True,
            "pilot": pilot,
            "model_effect_measured": False,
        },
    )
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.output)
    print(json.dumps({"status": plan["status"], "change": plan["change"]}, indent=2))


if __name__ == "__main__":
    main()
