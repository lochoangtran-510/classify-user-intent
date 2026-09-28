"""Recover a persisted promotion window before any full-champion policy window.

No inference, clustering, label release, or policy decision is repeated. Other
interruption boundaries deliberately fail closed and need a separate recovery.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from intent_mlops.inference.batch import public_stream, read_jsonl, sha256_file
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.evidence import ReviewRecord, ReviewStratum, canonical_sha256
from intent_mlops.retraining.monitoring import WindowObservation
from intent_mlops.retraining.review_selection import (
    ReviewCandidate,
    ReviewSelection,
    SelectedReview,
    StratifiedReviewSelector,
)
from intent_mlops.simulation.continuation import ReadOnlyRepository, inspect_source


def inspect_transition_checkpoint(source: Path, original: Path, stream: Path,
                                  oracle: Path, protocol: dict) -> dict:
    state = inspect_source(original, stream, protocol)
    promotion = protocol["champion_transition"]
    offset = state["count"]
    size = protocol["retrain"]["selected"]["window_size"]
    boundary = (offset // size + 1) * size
    repository = ReadOnlyRepository(source / "app.db")
    public = public_stream(stream)
    by_id = {e.event_id: e for e in repository.list_prediction_events(len(public) + 1)}
    count = len(by_id)
    if state["pending"] or not offset % size or not boundary <= count < boundary + size:
        raise ValueError("Recovery requires one closed mixed window and no full champion window")
    if set(by_id) != {r["event_id"] for r in public[:count]}:
        raise ValueError("Recovery database is not the exact stream prefix")
    events = [by_id[r["event_id"]] for r in public[:count]]
    if any(e.text != r["text"] for e, r in zip(events, public[:count], strict=True)):
        raise ValueError("Recovery prediction text mismatch")
    if any(replace(a, review_status="") != replace(b, review_status="")
           for a, b in zip(events[:offset], state["events"], strict=True)):
        raise ValueError("Historical predictions changed")
    if any(e.prediction.model_version != promotion["model_version"] for e in events[offset:]):
        raise ValueError("Recovery champion mismatch")
    if json.loads((source / "continuation-lock.json").read_text())["protocol"] != protocol:
        raise ValueError("Recovery policy changed")
    imported = json.loads((source / "continuation-import.json").read_text())
    if imported["offset"] != offset or imported["last_retrain_sequence"] != offset:
        raise ValueError("Recovery promotion/cooldown anchor mismatch")
    for name, digest in imported["source_sha256"].items():
        if sha256_file(original / name) != digest:
            raise ValueError("Recovery original source changed")
    if repository.list_retrain_jobs(10000) != ReadOnlyRepository(original / "app.db").list_retrain_jobs(10000):
        raise ValueError("Recovery contains additional retrain jobs")
    if any((source / "decisions").glob("*.json")) or (source / "retrain-decision.json").exists():
        raise ValueError("Recovery contains a policy decision")
    with repository._connect() as con:
        queue = [dict(r) for r in con.execute("SELECT * FROM review_queue ORDER BY rowid")]
    if any(r["status"] != "REVIEWED" for r in queue):
        raise ValueError("Recovery requires fully resolved persisted cohorts")
    old_ids = {r["sample_id"] for r in state["resolved"]}
    old_records = {r["sample_id"]: r for r in state["resolved"]}
    records = {r["sample_id"]: r for r in repository.list_structured_review_records()}
    if len(records) != len(queue) or any(
        records.get(i) != {k: r[k] for k in records.get(i, {})} or i not in records
        for i, r in old_records.items()
    ):
        raise ValueError("Recovery changed historical reviews")
    new_queue = [r for r in queue if r["event_id"] not in old_ids]
    budget = protocol["retrain"]["selected"]["review_budget_per_window"]
    cohort = events[boundary - size:boundary]
    cohort_ids = {e.event_id for e in cohort}
    if len(new_queue) != budget or any(r["event_id"] not in cohort_ids for r in new_queue):
        raise ValueError("Recovery review selection is incomplete or outside the mixed window")
    if any(r["created_at"] != events[boundary - 1].timestamp for r in new_queue):
        raise ValueError("Recovery review selection timestamp mismatch")
    members = tuple(SelectedReview(ReviewCandidate.from_prediction(by_id[r["event_id"]]),
                                   ReviewStratum(r["selection_stratum"]), r["inclusion_probability"])
                    for r in new_queue)
    audit_count = sum(m.stratum == ReviewStratum.RANDOM_AUDIT for m in members)
    selection = ReviewSelection(members, size, budget, budget - audit_count, audit_count)
    expected = StratifiedReviewSelector(budget, protocol["retrain"]["review"]["audit_fraction"],
                                       protocol["review"]["seed"] + boundary // size).select(
                                           [ReviewCandidate.from_prediction(e) for e in cohort])
    audit = lambda items: [m.to_dict() for m in items if m.stratum == ReviewStratum.RANDOM_AUDIT]
    if audit(members) != audit(expected.selected):
        raise ValueError("Recovery random audit differs from locked selection")
    # Read only already selected/reviewed labels; never synthesize a missing review.
    truth = {r["event_id"]: r for r in read_jsonl(oracle)}
    due = max(boundary, max(truth[r["event_id"]]["label_release_sequence"] for r in new_queue))
    if due > count or any(r["reviewed_at"] != events[due - 1].timestamp for r in new_queue):
        raise ValueError("Recovery review release timing mismatch")
    window_id = f"window-{boundary // size:04d}"
    new_reviews = []
    for r in new_queue:
        record = records[r["event_id"]]
        if record["resolved_label"] != truth[r["event_id"]]["true_intent"]:
            raise ValueError("Recovery persisted review label mismatch")
        new_reviews.append({**record, "released_at_sequence": due, "review_window_id": window_id})
    observation = WindowObservation(window_id, "MODEL_TRANSITION", size,
        sum(e.is_ood for e in cohort) / size,
        sum(e.prediction.confidence < protocol["retrain"]["monitoring"]["low_confidence_threshold"]
            for e in cohort) / size)
    windows = repository.list_monitoring_windows(10000)
    mixed = next((w for w in windows if w["window_id"] == window_id), None)
    if len(windows) != len(state["observations"]) + 1 or mixed is None:
        raise ValueError("Recovery monitoring window missing")
    distribution = Counter(e.prediction.predicted_intent for e in cohort)
    if (mixed["trigger_status"] != "MODEL_TRANSITION" or mixed["sample_count"] != size
            or mixed["ood_rate"] != observation.oos_rate
            or mixed["start_time"] != cohort[0].timestamp or mixed["end_time"] != cohort[-1].timestamp
            or mixed["mean_confidence"] != sum(e.prediction.confidence for e in cohort) / size
            or mixed["predicted_intent_distribution"] != {k: n / size for k, n in distribution.items()}):
        raise ValueError("Recovery monitoring differs from persisted predictions")
    # Reconstruct the accumulator from persisted reviews to verify provenance and ages.
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "accumulator.json"
        shutil.copyfile(original / "accumulator.json", path)
        store = NewIntentAccumulatorStore(path)
        from intent_mlops.config import PROJECT_ROOT
        manifest = json.loads((PROJECT_ROOT / promotion["serving_manifest"]).read_text())
        supported = manifest["intent_to_domain"]
        store.rollover_after_promotion(new_champion_version=promotion["model_version"],
            promoted_at=promotion["promoted_at"], supported_intents=supported)
        for r in new_reviews:
            expected_result = ("TRUE_OOS" if r["resolved_label"] == "oos" else
                               "EXISTING_INTENT" if r["resolved_label"] in supported else "NEW_INTENT")
            if r["result"] != expected_result:
                raise ValueError("Recovery review result disagrees with champion schema")
            if r["result"] == "NEW_INTENT":
                store.add(ReviewRecord.from_dict(r), reviewed_at=events[due - 1].timestamp,
                          window_sequence=boundary // size,
                          verified_previous_champion=protocol["stage1_closed"]["champion"])
        if store.snapshot() != NewIntentAccumulatorStore(source / "accumulator.json").snapshot():
            raise ValueError("Recovery accumulator provenance or intent ages differ")
    state.update(count=count, events=events, resolved=state["resolved"] + new_reviews,
        selections=state["selections"] + [{"window_id": window_id, "selected_at_sequence": boundary,
            "review_strategy": "cluster", "reconstructed_from": "persisted_sqlite_selection",
            "selection_seconds": None, **selection.to_dict()}],
        observations=state["observations"] + [asdict(observation)], pending=[], alerts=0,
        current_window=events[boundary:], last_retrain_sequence=offset,
        last_retrain_window=offset // size, last_failed_payload=None,
        skipped_legacy_windows=[window_id])
    return state


def load_checkpoint(pointer: Path, original: Path, stream: Path, oracle: Path, protocol: dict):
    envelope = json.loads(pointer.read_text())
    payload = envelope["checkpoint"]
    if canonical_sha256(payload) != envelope["checkpoint_sha256"]:
        raise ValueError("Recovery checkpoint hash mismatch")
    if payload["protocol_sha256"] != canonical_sha256(protocol):
        raise ValueError("Recovery checkpoint policy mismatch")
    source = Path(payload["source"])
    for name, digest in payload["source_sha256"].items():
        if sha256_file(source / name) != digest:
            raise ValueError(f"Recovery checkpoint source changed: {name}")
    state = inspect_transition_checkpoint(source, original, stream, oracle, protocol)
    if state["count"] != payload["preserved_requests"]:
        raise ValueError("Recovery checkpoint count mismatch")
    return source, state
