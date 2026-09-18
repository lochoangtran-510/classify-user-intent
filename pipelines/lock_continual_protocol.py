"""Close Stage 1 and record a prospective lock; does not deploy or launch jobs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.evidence import canonical_sha256

ROOT = Path(__file__).resolve().parents[1]
SESSION = "runtime/modal/live/sessions/20260913T091311-75b24ac1"
OUTPUT = ROOT / "configs/continual_stage2_lock.json"


def build_lock() -> dict:
    def read(name):
        return json.loads((ROOT / name).read_text())

    decision_path = "runtime/promotion/cluster20-development/decision.json"
    decision = read(decision_path)
    if decision["accepted"] or decision["reasons"] != ["G4_ood:paired_f1_delta_lcb"]:
        raise ValueError("Stage-1 rejection evidence changed")
    settings = read(f"{SESSION}/replay_settings.json")
    retrain = read(f"{SESSION}/development_policy.json")["policy"]
    summary = read(f"{SESSION}/summary.json")
    if summary["review_strategy"] != "cluster":
        raise ValueError("Expected cluster review baseline")
    accumulator = NewIntentAccumulatorStore(ROOT / SESSION / "accumulator.json")
    state = accumulator.snapshot()
    if state["active"]["champion_version"] != "qwen3-v0-90":
        raise ValueError("Unexpected accumulator champion")
    training_path = f"{SESSION}/snapshot/training_config.yaml"
    training = yaml.safe_load((ROOT / training_path).read_text())
    training.pop("sensitivity", None)
    training["data"].pop("unlocked_new_intents", None)
    promotion = {
        "limits": yaml.safe_load((ROOT / "configs/promotion_development.yaml").read_text())["selected"],
        "protocol": yaml.safe_load((ROOT / "configs/promotion_policy_stage1.yaml").read_text()),
    }
    promotion["protocol"].pop("sensitivity", None)
    promotion["protocol"].pop("development_protocol", None)
    sources = [decision_path, f"{SESSION}/replay_settings.json",
               f"{SESSION}/development_policy.json", f"{SESSION}/accumulator.json",
               f"{SESSION}/retrain-decision.json", f"{SESSION}/review_encoder.json",
               training_path, "configs/promotion_development.yaml",
               "configs/promotion_policy_stage1.yaml",
               "src/intent_mlops/retraining/pseudo_unknown.py",
               "src/intent_mlops/retraining/cluster_review.py"]
    retrain["review"]["selector"] = "cluster_plus_random_audit"
    # Prospective registration is not the legacy empirical freeze/pass certificate.
    retrain["status"] = "prospectively_locked_development"
    payload = {
        "schema_version": 1,
        "status": "prospectively_locked_development",
        "independent_confirmation": False,
        "stage1_closed": {
            "candidate": "candidate-20260913T091311-75b24ac1",
            "outcome": "rejected", "reasons": decision["reasons"],
            "champion": "qwen3-v0-90", "further_tuning": False,
        },
        "retrain": retrain,
        "review": {"strategy": "cluster", "budget_fraction": 0.20,
                   "audit_fraction": 0.25, "seed": settings["seed"],
                   "oracle_delay_requests": 50, "propagate_cluster_labels": False,
                   "encoder": read(f"{SESSION}/review_encoder.json")},
        "monitoring_baseline": settings["development_baseline"],
        "training": training,
        "candidate_calibration": {
            "alpha": 0.03, "score": "1-max_cosine_to_candidate_prototypes",
            "method": "budget_threshold", "implementation": sources[-2],
            "calibration_split": "stable hash half per supported known intent; seed 42",
            "exclude_true_oos_and_unsupported_intents": True,
            "recompute_for_each_candidate": True,
            "changes_current_champion_threshold": False,
        },
        "promotion": promotion,
        "continuation": {
            "source_session": SESSION, "preserve_pending_reviews": True,
            "preserve_global_sequence_and_intent_ages": True,
            "controller_receives_stage": False,
            "snapshot_scope": "all confirmed unsupported intents meeting readiness, across sessions",
            "initialize_from": "current champion adapter",
            "on_reject": "retain confirmed data and champion",
            "retry": "changed retrain payload AND existing request/window cooldown",
            "on_promote": "retain confirmed intents absent from new champion schema",
            "accumulated_counts": accumulator.counts(),
            "last_failed_payload_sha256": read(f"{SESSION}/retrain-decision.json")["retrain_payload_sha256"],
        },
        "execution": {
            "ready_to_replay": False,
            "pending": ["wire lock into continuation runner",
                        "restore database, pending reviews, accumulator and global counters",
                        "preserve unsupported intent evidence on promotion",
                        "verify retry guard and cross-session snapshot with regression tests"],
        },
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in sources},
    }
    return {"protocol": payload, "protocol_sha256": canonical_sha256(payload)}


def main():
    lock = build_lock()
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text()) != lock:
            raise SystemExit("Locked protocol or source evidence changed; refusing overwrite")
        print("Existing lock verified")
        return
    with OUTPUT.open("x") as handle:
        handle.write(json.dumps(lock, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Written {OUTPUT}; replay remains disabled pending integration")


if __name__ == "__main__":
    main()
