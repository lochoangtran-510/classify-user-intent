"""Audit a completed GPU stream without issuing any inference requests."""

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.inference.batch import public_stream, read_jsonl, sha256_file
from intent_mlops.retraining.policy import DevelopmentRetrainPolicy
from intent_mlops.retraining.review_selection import ReviewCandidate, StratifiedReviewSelector
from intent_mlops.simulation.batch_replay import write_json
from intent_mlops.training.contracts import TrainingInputContract


def verify(directory):
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["prediction_source"] == "live_modal_gpu" and not summary["inference_error"]
    data = ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
    public = public_stream(data / "stream.jsonl", summary["events_processed"])
    oracle = {r["event_id"]: r for r in read_jsonl(data / "oracle.jsonl")}
    assert sha256_file(data / "oracle.jsonl") == summary["oracle_sha256"]
    events = sorted(
        SQLiteRepository(directory / "app.db").list_prediction_events(4000),
        key=lambda e: e.event_id,
    )
    assert [e.event_id for e in events] == [r["event_id"] for r in public]
    assert all(e.text == r["text"] for e, r in zip(events, public, strict=True))
    by_id = {e.event_id: e for e in events}
    settings = json.loads((directory / "replay_settings.json").read_text())
    if summary.get("policy_prospectively_locked"):
        from intent_mlops.simulation.continuation import ProspectivePolicy, load_lock

        lock = load_lock(directory / "continuation-lock.json", ROOT)
        protocol = lock["protocol"]
        assert lock["protocol_sha256"] == summary["continuation_protocol_sha256"]
        draft = protocol["retrain"]
        budget = draft["selected"]["review_budget_per_window"]
        expected_settings = {"selected": draft["selected"], "seed": protocol["review"]["seed"],
                             "development_baseline": protocol["monitoring_baseline"],
                             "replay_per_old_intent": protocol["training"]["data"]["replay_per_old_intent"]}
        assert settings == expected_settings
        assert json.loads((directory / "development_policy.json").read_text()) == ProspectivePolicy(draft).envelope
    else:
        expected_settings = yaml.safe_load((ROOT / "configs/stream_development.yaml").read_text())
        budget = 50 if summary.get("review_strategy") == "cluster" else 100
        expected_settings["selected"]["review_budget_per_window"] = budget
        assert settings == expected_settings
        draft = yaml.safe_load((ROOT / "configs/retrain_policy_stage1.yaml").read_text())
        assert json.loads((directory / "development_policy.json").read_text()) == (
            DevelopmentRetrainPolicy(draft, expected_settings["selected"]).envelope
        )
    selections = read_jsonl(directory / "review-selection.jsonl")
    reviews = read_jsonl(directory / "resolved-reviews.jsonl")
    reviewed = {r["sample_id"]: r for r in reviews}
    assert len(reviewed) == len(reviews) == summary["review_samples_resolved"]
    all_selected = set()
    timeline = []
    for index, window in enumerate(selections, 1):
        at = window["selected_at_sequence"]
        size = settings["selected"]["window_size"]
        candidates = [ReviewCandidate.from_prediction(e) for e in events[at - size : at]]
        expected = (
            StratifiedReviewSelector(
                budget=budget,
                audit_fraction=draft["review"]["audit_fraction"],
                seed=settings["seed"] + index,
            )
            .select(candidates)
            .to_dict()
        )
        audit = lambda w: [r for r in w["selected"] if r["stratum"] == "RANDOM_AUDIT"]
        assert audit(window) == audit(expected)
        ids = {r["candidate"]["sample_id"] for r in window["selected"]}
        assert len(ids) == budget and not ids & all_selected
        assert all(at - size < oracle[i]["arrival_sequence"] <= at for i in ids)
        all_selected.update(ids)
        due = max(oracle[i]["label_release_sequence"] for i in ids)
        completed = ids & reviewed.keys()
        assert not completed or completed == ids
        for sample_id in completed:
            r = reviewed[sample_id]
            assert r["released_at_sequence"] == max(at, due) <= len(events)
            assert r["resolved_label"] == oracle[sample_id]["true_intent"]
            assert r["source_model_version"] == by_id[sample_id].prediction.model_version
        timeline.append(
            {
                "window": window["window_id"],
                "selected_at": at,
                "due_at": due,
                "resolved": len(completed),
            }
        )
    assert reviewed.keys() <= all_selected
    assert len(all_selected) == summary["review_samples_selected"]
    snapshot = None
    if summary["first_retrain_request"]:
        at = summary["first_retrain_request"]["at_sequence"]
        assert at == len(events)
        root = directory / "snapshot"
        TrainingInputContract().validate(root)
        manifest = json.loads((root / "promotion_data_manifest.json").read_text())
        for name, digest in manifest["artifact_sha256"].items():
            assert sha256_file(root / name) == digest
        train, replay, validation = [
            read_jsonl(root / name) for name in ("train.jsonl", "replay.jsonl", "validation.jsonl")
        ]
        for row in train:
            r = reviewed[row["sample_id"]]
            assert row["confirmed_by_review"] and r["result"] == "NEW_INTENT"
            assert row["label"] == r["resolved_label"] and r["released_at_sequence"] <= at
            assert row["text"] == by_id[row["sample_id"]].text
        assert not {r["text"].strip().casefold() for r in train + replay} & {
            r["text"].strip().casefold() for r in validation
        }
        snapshot = {
            "new_intents": manifest["new_intents"],
            "new_train_samples": len(train),
            "replay_samples": len(replay),
            "validation_samples": len(validation),
            "manifest_sha256": sha256_file(root / "promotion_data_manifest.json"),
        }
    result = {
        "session_id": directory.name,
        "verified": True,
        "events": len(events),
        "review_strategy": summary.get("review_strategy", "ood"),
        "review_budget_per_window": budget,
        "review_provider": "delayed_oracle_simulation",
        "review_strata": dict(Counter(r["stratum"] for r in reviews)),
        "review_results": dict(Counter(r["result"] for r in reviews)),
        "release_timeline": timeline,
        "early_label_violations": 0,
        "unselected_review_violations": 0,
        "paired_random_audit_verified": True,
        "effective_policy_verified": True,
        "snapshot": snapshot,
        "mlflow_run_id": summary.get("mlflow_run_id"),
    }
    write_json(directory / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory), indent=2))


if __name__ == "__main__":
    main()
