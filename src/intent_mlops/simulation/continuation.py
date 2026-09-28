"""Verified continuation state. Benchmark boundaries never enter the controller."""
from __future__ import annotations

import importlib.metadata
import json
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.inference.batch import public_stream, read_jsonl, sha256_file
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.evidence import RetrainEvidence, ReviewStratum, canonical_sha256
from intent_mlops.retraining.monitoring import WindowObservation
from intent_mlops.retraining.policy import FrozenRetrainPolicy, RetrainDecision
from intent_mlops.retraining.review_selection import (
    ReviewCandidate,
    ReviewSelection,
    SelectedReview,
)


class ReadOnlyRepository(SQLiteRepository):
    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(f"file:{self.database_path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()


class ProspectivePolicy(FrozenRetrainPolicy):
    def __init__(self, policy):
        if policy.get("status") != "prospectively_locked_development":
            raise ValueError("Expected prospective development policy")
        self.policy_path = None
        self.envelope = {"policy": policy, "policy_sha256": canonical_sha256(policy)}


def load_lock(path: Path, root: Path) -> dict:
    envelope = json.loads(path.read_text())
    policy = envelope["protocol"]
    if envelope["protocol_sha256"] != canonical_sha256(policy):
        raise ValueError("Continuation policy hash mismatch")
    if policy["status"] != "prospectively_locked_development":
        raise ValueError("Unsupported continuation policy")
    for name, digest in policy["source_sha256"].items():
        source = (root / name).resolve()
        if not source.is_relative_to(root.resolve()) or sha256_file(source) != digest:
            raise ValueError(f"Continuation source hash mismatch: {name}")
    return envelope


def inspect_source(source: Path, stream: Path, protocol: dict) -> dict:
    """Read-only legacy-session import; preserve incomplete windows and pending cohorts."""
    summary = json.loads((source / "summary.json").read_text())
    count = int(summary["events_processed"])
    public = public_stream(stream)
    repository = ReadOnlyRepository(source / "app.db")
    rows = repository.list_prediction_events(count + 1)
    by_id = {event.event_id: event for event in rows}
    if len(rows) != count or set(by_id) != {r["event_id"] for r in public[:count]}:
        raise ValueError("Source database is not the exact consumed stream prefix")
    events = [by_id[row["event_id"]] for row in public[:count]]
    champion = protocol["stage1_closed"]["champion"]
    if any(e.text != row["text"] or e.prediction.model_version != champion
           for e, row in zip(events, public[:count], strict=True)):
        raise ValueError("Source text or champion mismatch")
    decision = RetrainDecision.from_dict(json.loads((source / "retrain-decision.json").read_text()))
    first = summary["first_retrain_request"]
    if first["decision"] != decision.to_dict():
        raise ValueError("Source rejection/trigger mismatch")
    evidence = RetrainEvidence.from_dict(json.loads(
        (source / "evidence" / f"{decision.window_id}.json").read_text()))
    if evidence.evidence_sha256 != decision.evidence_sha256:
        raise ValueError("Failed candidate evidence hash mismatch")
    if decision.retrain_payload_sha256 != protocol["continuation"]["last_failed_payload_sha256"]:
        raise ValueError("Failed payload differs from locked protocol")
    accumulator = NewIntentAccumulatorStore(source / "accumulator.json")
    if accumulator.snapshot()["active"]["champion_version"] != champion:
        raise ValueError("Accumulator champion mismatch")
    if accumulator.counts() != protocol["continuation"]["accumulated_counts"]:
        raise ValueError("Accumulator counts changed")
    resolved = read_jsonl(source / "resolved-reviews.jsonl")
    selections = read_jsonl(source / "review-selection.jsonl")
    observations = read_jsonl(source / "monitoring.jsonl")
    resolved_ids = {row["sample_id"] for row in resolved}
    if len(resolved_ids) != len(resolved) or not resolved_ids <= set(by_id):
        raise ValueError("Invalid resolved review IDs")
    if any(row["released_at_sequence"] > count for row in resolved):
        raise ValueError("Source contains premature review records")
    accumulated = {r.sample_id: r.to_dict() for r in accumulator.records()}
    actual = {row["sample_id"]: {k: row[k] for k in accumulated[row["sample_id"]]}
              for row in resolved if row["sample_id"] in accumulated}
    if actual != accumulated:
        raise ValueError("Accumulator and resolved reviews differ")
    selected = protocol["retrain"]["selected"]
    size = selected["window_size"]
    if len(observations) != count // size or len(selections) != len(observations):
        raise ValueError("Incomplete source window metadata")
    alerts = 0
    pending = []
    baseline = protocol["monitoring_baseline"]
    for number, (raw, choice) in enumerate(zip(observations, selections, strict=True), 1):
        observation = WindowObservation(**raw)
        cohort = events[(number - 1) * size:number * size]
        if observation != WindowObservation.from_events(
                observation.window_id, cohort,
                low_confidence_threshold=protocol["retrain"]["monitoring"]["low_confidence_threshold"]):
            raise ValueError("Monitoring metadata differs from source predictions")
        if choice["window_id"] != observation.window_id or choice["selected_at_sequence"] != number * size:
            raise ValueError("Window chronology mismatch")
        alerts = alerts + 1 if (observation.oos_rate > baseline["oos_rate_threshold"] or
                               observation.low_conf_rate > baseline["low_conf_rate_threshold"]) else 0
        members = tuple(SelectedReview(ReviewCandidate(**item["candidate"]),
                                      ReviewStratum(item["stratum"]), item["inclusion_probability"])
                        for item in choice["selected"])
        ids = {item.candidate.sample_id for item in members}
        cohort_candidates = {e.event_id: ReviewCandidate.from_prediction(e) for e in cohort}
        if any(cohort_candidates.get(item.candidate.sample_id) != item.candidate for item in members):
            raise ValueError("Review selection differs from source predictions")
        if ids & resolved_ids and not ids <= resolved_ids:
            raise ValueError("Partially resolved review cohort is unsupported")
        if not ids <= resolved_ids:
            selection = ReviewSelection(members, choice["population_size"], choice["requested_budget"],
                                        choice["discovery_count"], choice["audit_count"])
            pending.append((number, observation, selection, alerts,
                            events[(number - 1) * size:number * size]))
    # Rebase only the policy fingerprint; unchanged labels must still block retry.
    rebased = dict(evidence.to_dict())
    rebased["training_policy_sha256"] = canonical_sha256(protocol["training"])
    failed_payload = RetrainEvidence.from_dict(rebased).retrain_payload_sha256
    return {"count": count, "events": events, "resolved": resolved, "selections": selections,
            "observations": observations, "pending": pending, "alerts": alerts,
            "current_window": events[(count // size) * size:],
            "last_retrain_sequence": first["at_sequence"],
            "last_retrain_window": first["at_sequence"] // size,
            "last_failed_payload": failed_payload}


def restore_source(source: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    # SQLite backup also handles a source WAL without modifying the source database.
    with (sqlite3.connect(f"file:{source / 'app.db'}?mode=ro", uri=True) as old,
          sqlite3.connect(output / "app.db") as new):
        old.backup(new)
    shutil.copyfile(source / "accumulator.json", output / "accumulator.json")


def preflight(root: Path, gateway=None, lock_path: Path | None = None,
              checkpoint_path: Path | None = None) -> dict:
    """Validate artifacts locally, without contacting Modal or accessing future labels."""
    envelope = load_lock(lock_path or root / "configs/continual_stage2_lock.json", root)
    protocol = envelope["protocol"]
    source = root / protocol["continuation"]["source_session"]
    data = root / "data/processed/clinc_cgid_90_20_20_20_v1"
    state = inspect_source(source, data / "stream.jsonl", protocol)
    summary = json.loads((source / "summary.json").read_text())
    promotion = protocol.get("champion_transition")
    manifest_path = root / (promotion["serving_manifest"] if promotion else "configs/modal_v0_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    expected_manifest_hash = promotion["serving_manifest_sha256"] if promotion else summary["stream_manifest_sha256"]
    if sha256_file(manifest_path) != expected_manifest_hash:
        raise ValueError("Serving manifest differs from source champion")
    if gateway is not None and (gateway.manifest != manifest or
                                gateway.manifest_sha256 != sha256_file(manifest_path)):
        raise ValueError("Configured gateway differs from source champion")
    if promotion:
        if manifest["model_version"] != promotion["model_version"]:
            raise ValueError("Promoted model identity mismatch")
        for name, digest in manifest["artifact_sha256"].items():
            if sha256_file(root / promotion["bundle"] / name) != digest:
                raise ValueError(f"Champion bundle changed: {name}")
    encoder = protocol["review"]["encoder"]
    for name, version in encoder["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Locked encoder package mismatch: {name}")
    cache = root / "runtime/review-embeddings/model-cache"
    for name, digest in encoder["model_files_sha256"].items():
        if sha256_file(cache / name) != digest:
            raise ValueError("Locked cluster encoder files changed")
    # Check chronology/release offsets, never select samples using their labels/stage.
    public = public_stream(data / "stream.jsonl")
    if sha256_file(data / "oracle.jsonl") != summary["oracle_sha256"]:
        raise ValueError("Oracle differs from source experiment")
    oracle = read_jsonl(data / "oracle.jsonl")
    if len(public) != len(oracle):
        raise ValueError("Oracle/public count mismatch")
    delay = protocol["review"]["oracle_delay_requests"]
    for sequence, (row, truth) in enumerate(zip(public, oracle, strict=True), 1):
        if (row["event_id"] != truth["event_id"] or truth["arrival_sequence"] != sequence
                or truth["label_release_sequence"] != sequence + delay):
            raise ValueError("Oracle release schedule changed")
    if checkpoint_path is not None:
        from intent_mlops.simulation.transition_recovery import load_checkpoint
        source, state = load_checkpoint(checkpoint_path, source, data / "stream.jsonl",
                                        data / "oracle.jsonl", protocol)
    return {"status": "local_preflight_passed", "protocol_sha256": envelope["protocol_sha256"],
            "source_session": str(source), "next_sequence": state["count"] + 1,
            "stop_sequence_limit": 4000, "preserved_requests": state["count"],
            "preserved_resolved_reviews": len(state["resolved"]),
            "preserved_pending_cohorts": len(state["pending"]),
            "preserved_partial_window_requests": len(state["current_window"]),
            "recovery_checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "new_intent_counts": {label: count for label, count in (
                NewIntentAccumulatorStore(source / "accumulator.json").counts() if checkpoint_path else
                protocol["continuation"]["accumulated_counts"]).items()
                                  if not promotion or label not in manifest["intent_to_domain"]},
            "champion_version": manifest["model_version"],
            "after_promotion": bool(promotion),
            "last_retrain_sequence": state["last_retrain_sequence"],
            "last_failed_payload_rebased": None if promotion else state["last_failed_payload"],
            "remote_service_checked": False, "training_jobs_launched": 0,
            "input_sha256": {name: sha256_file(data / name) for name in
                             ("stream.jsonl", "oracle.jsonl", "validation_pool.jsonl",
                              "initial_train_stage0.jsonl")}}
