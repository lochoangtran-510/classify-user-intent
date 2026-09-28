"""Prepare a verified checkpoint from a stopped promotion-window session; no GPU."""
import argparse
import json
from pathlib import Path

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.simulation.batch_replay import write_json
from intent_mlops.simulation.continuation import load_lock
from intent_mlops.simulation.transition_recovery import inspect_transition_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    lock = load_lock(ROOT / "configs/champion_continuation_lock.json", ROOT)
    original = ROOT / lock["protocol"]["continuation"]["source_session"]
    data = ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
    state = inspect_transition_checkpoint(source, original, data / "stream.jsonl",
                                          data / "oracle.jsonl", lock["protocol"])
    payload = {"source": str(source), "protocol_sha256": lock["protocol_sha256"],
        "preserved_requests": state["count"], "preserved_reviews": len(state["resolved"]),
        "promotion_sequence": state["last_retrain_sequence"],
        "recovery_scope": "closed_mixed_window_before_first_full_champion_window",
        "source_sha256": {p.name: sha256_file(p) for p in sorted(source.iterdir()) if p.is_file()
                          and not p.name.endswith(("-shm", ".tmp"))},
        "gpu_requests_repeated": 0, "reviews_reselected": 0, "training_jobs_launched": 0}
    pointer = ROOT / "runtime/modal/champion5/continuation-checkpoint.json"
    if pointer.exists():
        raise ValueError("Recovery checkpoint already exists; do not overwrite provenance")
    write_json(pointer, {"checkpoint": payload, "checkpoint_sha256": canonical_sha256(payload)})
    write_json(source.parent.parent / "transition-recovery-verification.json", {
        **payload, "verified": True, "next_sequence": state["count"] + 1,
        "partial_window_requests": len(state["current_window"]),
        "legacy_windows_excluded_from_policy": state["skipped_legacy_windows"],
        "selection_provenance": "persisted SQLite rows; discovery was not recomputed",
        "random_audit_verified": True, "accumulator_provenance_and_ages_verified": True,
        "early_label_violations": 0,
    })
    print(json.dumps({"checkpoint": str(pointer), "next_sequence": state["count"] + 1,
                      "reviews": len(state["resolved"]), "promotion_sequence": state["last_retrain_sequence"]}))


if __name__ == "__main__":
    main()
