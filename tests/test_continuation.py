from copy import deepcopy

import numpy as np
import pytest

from intent_mlops.retraining.evidence import RetrainEvidence, canonical_sha256
from intent_mlops.retraining.policy import RetrainAction
from intent_mlops.simulation.batch_replay import read_jsonl, replay_batch, write_jsonl
from intent_mlops.simulation.continuation import (
    ProspectivePolicy,
    inspect_source,
    load_lock,
)
from tests.test_batch_replay import make_batch, small_policy


def encoder(rows):
    return {r["event_id"]: np.array([1., i + 1.]) for i, r in enumerate(rows)}


def prepare(tmp_path, source_limit=8):
    import json

    bundle, stream, oracle = make_batch(tmp_path, count=16)
    rows = read_jsonl(oracle)
    for row in rows:
        if row["arrival_sequence"] > 4:
            row["true_intent"] = "new-b"
    write_jsonl(oracle, rows)
    draft, settings, training = small_policy()
    source = tmp_path / "source"
    summary = replay_batch(bundle=bundle, stream=stream, oracle=oracle, output=source,
                           draft=draft, settings=settings, training_policy=training,
                           limit=source_limit, stop_on_retrain=False, window_encoder=encoder)
    policy = json.loads((source / "development_policy.json").read_text())["policy"]
    policy["status"] = "prospectively_locked_development"
    training = {k: v for k, v in training.items() if k != "sensitivity"}
    training["data"]["replay_per_old_intent"] = 10
    protocol = {"status": "prospectively_locked_development", "retrain": policy,
                "stage1_closed": {"champion": "v0"}, "training": training,
                "review": {"seed": 42}, "monitoring_baseline": settings["development_baseline"],
                "source_sha256": {},
                "continuation": {"last_failed_payload_sha256": summary["first_retrain_request"]["decision"]["retrain_payload_sha256"],
                                 "accumulated_counts": summary["new_intent_counts"]}}
    envelope = {"protocol": protocol, "protocol_sha256": canonical_sha256(protocol)}
    return bundle, stream, oracle, source, envelope, draft, settings, training


def test_continuation_preserves_pending_reviews_and_materializes_both_sessions(tmp_path):
    import json

    from intent_mlops.inference.batch import sha256_file

    bundle, stream, oracle, source, lock, draft, settings, training = prepare(tmp_path)
    import gc

    gc.collect()  # Flush fixture-owned SQLite handles before taking a file fingerprint.
    original_hash = sha256_file(source / "app.db")
    restored = inspect_source(source, stream, lock["protocol"])
    assert restored["count"] == 8
    assert len(restored["pending"]) == 1
    assert len(restored["resolved"]) == 2
    output = tmp_path / "continued"
    result = replay_batch(bundle=bundle, stream=stream, oracle=oracle, output=output,
                          draft=draft, settings=settings, training_policy=training,
                          continuation=lock, continuation_source=source,
                          limit=8, window_encoder=encoder)
    assert result["first_retrain_request"]["at_sequence"] == 10
    assert result["session_events_processed"] == 2
    assert result["events_processed"] == 10
    assert result["review_samples_resolved"] == 4
    confirmed = read_jsonl(output / "confirmed-new.jsonl")
    assert {r["label"] for r in confirmed} == {"new", "new-b"}
    assert {r["sample_id"] for r in read_jsonl(source / "confirmed-new.jsonl")} <= {r["sample_id"] for r in confirmed}
    reviews = read_jsonl(output / "resolved-reviews.jsonl")
    assert all(r["released_at_sequence"] >= int(r["sample_id"][1:]) + 2 for r in reviews)
    assert sha256_file(source / "app.db") == original_hash
    evidence = json.loads(next((output / "evidence").glob("*.json")).read_text())
    assert not any(key in evidence for key in ("stage", "benchmark_stage", "phase"))
    assert evidence["requests_since_last_retrain"] == 10 - restored["last_retrain_sequence"]
    assert result["training_jobs_launched"] == 0

    from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot

    snapshot = output / "snapshot"
    manifest = build_continual_training_snapshot(
        output_dir=snapshot,
        champion_schema={"schema_version": "s0", "oos_label": "oos",
                         "intents": [{"name": "old", "id": 0, "domain": "domain"}]},
        parent_model={"model_version": "v0"}, confirmed_new_rows=confirmed,
        old_training_rows=[{"sample_id": "old-train", "text": "old train", "label": "old"}],
        validation_pool=[{"sample_id": f"val-{label}-{i}", "text": f"validation {label} {i}",
                          "label": label} for label in ("old", "new", "new-b") for i in range(10)],
        training_policy=training,
        config=SnapshotConfig(candidate_version="candidate2", data_version="data2",
                              schema_version="s2", min_train_samples_per_new_intent=1,
                              min_total_new_train_samples=2, replay_per_old_intent=1,
                              replay_oos_samples=0),
    )
    assert manifest["new_intents"] == ["new", "new-b"]
    assert manifest["champion_version"] == "v0"
    assert len(read_jsonl(snapshot / "train.jsonl")) == 4


def test_unchanged_failed_data_stays_blocked_after_policy_fingerprint_change(tmp_path):
    import json
    from dataclasses import replace

    _, stream, _, source, lock, *_ = prepare(tmp_path)
    state = inspect_source(source, stream, lock["protocol"])
    previous = RetrainEvidence.from_dict(json.loads(next((source / "evidence").glob("*.json")).read_text()))
    evidence = replace(previous, training_policy_sha256=canonical_sha256(lock["protocol"]["training"]),
                       last_failed_payload_sha256=state["last_failed_payload"],
                       requests_since_last_retrain=9999, windows_since_last_retrain=99)
    decision = ProspectivePolicy(lock["protocol"]["retrain"]).decide(evidence)
    assert decision.action == RetrainAction.ACCUMULATE_ONLY
    assert "UNCHANGED_FAILED_EVIDENCE" in decision.reason_codes


def test_lock_tampering_and_source_chronology_fail_closed(tmp_path):
    import json

    _, stream, _, source, lock, *_ = prepare(tmp_path)
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock))
    assert load_lock(path, tmp_path) == lock
    bad = deepcopy(lock)
    bad["protocol"]["review"]["seed"] = 1
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="hash"):
        load_lock(path, tmp_path)
    rows = read_jsonl(stream)
    rows[0]["text"] = "unrelated manual input"
    write_jsonl(stream, rows)
    with pytest.raises(ValueError, match="text"):
        inspect_source(source, stream, lock["protocol"])


def test_stop_before_pending_labels_due_does_not_flush_oracle(tmp_path):
    bundle, stream, oracle, source, lock, draft, settings, training = prepare(tmp_path)
    result = replay_batch(bundle=bundle, stream=stream, oracle=oracle,
                          output=tmp_path / "short", draft=draft, settings=settings,
                          training_policy=training, continuation=lock,
                          continuation_source=source, limit=1, window_encoder=encoder)
    assert result["events_processed"] == 9
    assert result["review_samples_resolved"] == 2
    assert result["review_samples_pending"] == 2
    assert result["first_retrain_request"] is None


def test_partial_window_continues_without_dropping_or_repredicting_prefix(tmp_path):
    bundle, stream, oracle, source, lock, draft, settings, training = prepare(tmp_path, source_limit=6)
    state = inspect_source(source, stream, lock["protocol"])
    assert [e.event_id for e in state["current_window"]] == ["e5", "e6"]
    result = replay_batch(bundle=bundle, stream=stream, oracle=oracle,
                          output=tmp_path / "partial", draft=draft, settings=settings,
                          training_policy=training, continuation=lock,
                          continuation_source=source, limit=4, window_encoder=encoder)
    assert result["events_processed"] == 10
    assert result["session_events_processed"] == 4
    selections = read_jsonl(tmp_path / "partial/review-selection.jsonl")
    assert [r["selected_at_sequence"] for r in selections] == [4, 8]
    assert result["first_retrain_request"]
