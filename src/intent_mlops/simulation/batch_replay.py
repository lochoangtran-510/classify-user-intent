"""Chronological, delayed-review replay of frozen GPU predictions (development)."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from intent_mlops.data.confirmed import materialize_confirmed_training_rows
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import MonitoringMetrics, PredictionEvent
from intent_mlops.inference.batch import load_batch_events, public_stream, read_jsonl, sha256_file
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.decision_store import RetrainDecisionStore
from intent_mlops.retraining.evidence import (
    RetrainEvidence,
    ReviewRecord,
    ReviewResult,
    canonical_sha256,
)
from intent_mlops.retraining.monitoring import WindowObservation
from intent_mlops.retraining.policy import DevelopmentRetrainPolicy, RetrainAction
from intent_mlops.retraining.review_selection import ReviewCandidate, StratifiedReviewSelector


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


class DelayedReviewOracle:
    """Benchmark-only label provider. Controller sees only selected, due reviews."""

    def __init__(self, path: Path, event_ids: list[str]):
        rows = read_jsonl(path)
        self._rows = {row["event_id"]: row for row in rows}
        if len(self._rows) != len(rows):
            raise ValueError("duplicate oracle event IDs")
        for sequence, event_id in enumerate(event_ids, 1):
            row = self._rows[event_id]
            if row["arrival_sequence"] != sequence:
                raise ValueError("oracle and public stream chronology do not match")
            if row["label_release_sequence"] < sequence:
                raise ValueError("oracle release precedes arrival")

    def due(self, event_id: str, sequence: int) -> bool:
        return self._rows[event_id]["label_release_sequence"] <= sequence

    def label(self, event_id: str, sequence: int) -> str:
        if not self.due(event_id, sequence):
            raise ValueError("oracle label requested before its release time")
        return str(self._rows[event_id]["true_intent"])


def replay_batch(
    *, bundle: Path, stream: Path, oracle: Path, output: Path,
    draft: dict, settings: dict, training_policy: dict,
    live_gateway=None, limit: int | None = None, wall_clock: bool = False,
    before_event: Callable[[], bool] | None = None,
    on_progress: Callable[[dict], None] | None = None,
    selector_factory=None, stop_on_retrain: bool = True, window_encoder=None,
    continuation: dict | None = None, continuation_source: Path | None = None,
    checkpoint_path: Path | None = None,
    cycle_checkpoint: dict | None = None,
) -> dict:
    if selector_factory is not None and window_encoder is not None:
        raise ValueError("Choose one review selector")
    if live_gateway is not None and (selector_factory is not None or not stop_on_retrain):
        raise ValueError("Review experiments are offline only")
    maximum = (continuation['protocol'].get('execution', {}).get('stop_sequence_limit', 4000)
               if continuation is not None else 2000)
    if limit is not None and not 1 <= limit <= maximum:
        raise ValueError("development limit must be between 1 and 2000")
    state = None
    transition = None
    offset = 0
    if continuation is not None:
        from intent_mlops.simulation.continuation import ProspectivePolicy, inspect_source

        if continuation_source is None or selector_factory is not None or window_encoder is None:
            raise ValueError("Locked continuation requires source state and cluster encoder")
        if not stop_on_retrain:
            raise ValueError("Continuation must stop at retrain")
        protocol = continuation["protocol"]
        if canonical_sha256(protocol) != continuation["protocol_sha256"]:
            raise ValueError("Continuation hash mismatch")
        if cycle_checkpoint is not None:
            from intent_mlops.simulation.cycle_checkpoint import inspect_checkpoint

            state = inspect_checkpoint(continuation_source, cycle_checkpoint, stream, protocol)
        else:
            state = inspect_source(continuation_source, stream, protocol)
        transition = protocol.get("champion_transition")
        if cycle_checkpoint is not None:
            transition = cycle_checkpoint['checkpoint'].get('transition') or transition
        elif checkpoint_path is not None:
            from intent_mlops.simulation.transition_recovery import load_checkpoint
            continuation_source, state = load_checkpoint(
                checkpoint_path, continuation_source, stream, oracle, protocol)
        elif transition:
            # Keep global window IDs and due reviews, but restart champion-specific alerts.
            state["alerts"] = 0
            state["last_failed_payload"] = None
            state["last_retrain_sequence"] = state["count"]
            state["last_retrain_window"] = state["count"] // protocol["retrain"]["selected"]["window_size"]
        offset = state["count"]
        # No caller overrides can silently alter the locked experimental choices.
        draft = protocol["retrain"]
        settings = {"selected": draft["selected"], "seed": protocol["review"]["seed"],
                    "development_baseline": protocol["monitoring_baseline"],
                    "replay_per_old_intent": protocol["training"]["data"]["replay_per_old_intent"]}
        training_policy = protocol["training"]
        policy = ProspectivePolicy(draft)
    else:
        policy = DevelopmentRetrainPolicy(draft, settings["selected"])
    all_public = public_stream(stream)
    end = min(offset + (limit or maximum), maximum, len(all_public))
    if offset >= end:
        raise ValueError("No requests remain within the declared replay horizon")
    if live_gateway is None:
        events, manifest = load_batch_events(bundle, stream)
        if len(events) < end:
            if continuation is not None:
                raise ValueError("Batch predictions do not cover the continuation horizon")
            end = len(events)
        events = events[offset:end]
        sources = [{"event_id": e.event_id, "timestamp": e.timestamp, "text": e.text} for e in events]
    else:
        manifest = live_gateway.manifest
        sources = all_public[offset:end]
        events = []
    expected_champion = (transition["model_version"] if transition else
                         protocol["stage1_closed"]["champion"] if continuation else None)
    if continuation is not None and manifest["model_version"] != expected_champion:
        raise ValueError("Continuation gateway is not the locked champion")
    if output.exists() and any(output.iterdir()):
        raise ValueError("replay output must be empty; use a new experiment directory")
    selected = settings["selected"]
    window_size = int(selected["window_size"])
    baseline = settings["development_baseline"]
    threshold = float(draft["monitoring"]["low_confidence_threshold"])
    oracle_service = DelayedReviewOracle(oracle, [row["event_id"] for row in all_public[:end]])
    labels = set(manifest["intent_to_domain"])
    output.mkdir(parents=True, exist_ok=True)
    if state is not None:
        from intent_mlops.simulation.continuation import restore_source

        restore_source(continuation_source, output)
        write_json(output / "continuation-lock.json", continuation)
        if checkpoint_path is not None:
            write_json(output / "recovery-checkpoint.json", json.loads(checkpoint_path.read_text()))
        write_json(output / "continuation-import.json", {
            "source": str(continuation_source), "offset": offset,
            "last_failed_payload_sha256": state["last_failed_payload"],
            "last_retrain_sequence": state["last_retrain_sequence"],
            "source_sha256": {name: sha256_file(continuation_source / name) for name in
                              ("app.db", "accumulator.json", "resolved-reviews.jsonl",
                               "review-selection.jsonl", "monitoring.jsonl", "summary.json")
                              if (continuation_source / name).is_file()},
        })
    repository = SQLiteRepository(output / "app.db")
    repository.initialize()
    accumulator = NewIntentAccumulatorStore(output / "accumulator.json")
    if transition:
        accumulator.rollover_after_promotion(
            new_champion_version=manifest["model_version"],
            promoted_at=transition["promoted_at"], supported_intents=labels)
    decisions = RetrainDecisionStore(output / "decisions")
    write_json(output / "development_policy.json", policy.envelope)
    write_json(output / "replay_settings.json", settings)
    pending = state["pending"] if state else []
    resolved = state["resolved"] if state else []
    selections = state["selections"] if state else []
    observations = state["observations"] if state else []
    alerts = state["alerts"] if state else 0
    first_request = None
    current_window = state["current_window"] if state else []
    processed = offset
    arrived = [{"event_id": e.event_id, "text": e.text, "timestamp": e.timestamp}
               for e in state["events"]] if state else []
    inference_error = None
    selection_seconds = 0.0
    skipped_legacy_windows = state.get("skipped_legacy_windows", []) if state else []
    def progress():
        return {"events_processed": processed, "review_samples_resolved": len(resolved),
                "review_samples_selected": sum(len(row["selected"]) for row in selections),
                "new_intent_counts": accumulator.counts(), "first_retrain_request": first_request}

    for local_sequence, source in enumerate(sources, 1):
        sequence = offset + local_sequence
        if before_event and not before_event():
            break
        timestamp = datetime.now(UTC).isoformat() if wall_clock else source["timestamp"]
        if live_gateway is None:
            event = replace(events[local_sequence - 1], timestamp=timestamp)
        else:
            try:
                prediction = (live_gateway.predict_event(source) if hasattr(live_gateway, 'predict_event')
                              else live_gateway.predict(source["text"]))
                if hasattr(live_gateway, 'event_timestamp'):
                    timestamp = live_gateway.event_timestamp(source, timestamp)
            except RemoteInferenceError:
                inference_error = "Live inference failed; no substitute prediction was saved."
                break
            event = PredictionEvent(source["event_id"], timestamp, source["text"], prediction,
                                    prediction.detector_score,
                                    prediction.detector_score >= manifest["threshold"], "NOT_SELECTED")
        arrived.append({"event_id": event.event_id, "text": event.text, "timestamp": event.timestamp})
        processed = sequence
        repository.save_prediction(event)
        current_window.append(event)
        if len(current_window) == window_size:
            window_number = sequence // window_size
            window_id = f"window-{window_number:04d}"
            current_champion_window = all(
                item.prediction.model_version == manifest["model_version"] for item in current_window)
            if transition and not current_champion_window:
                # Explicit transition aggregate for review scheduling/display only.
                observation = WindowObservation(
                    window_id, "MODEL_TRANSITION", len(current_window),
                    sum(e.is_ood for e in current_window) / len(current_window),
                    sum(e.prediction.confidence < threshold for e in current_window) / len(current_window))
            else:
                observation = WindowObservation.from_events(
                    window_id, current_window, low_confidence_threshold=threshold,
                )
            anomalous = (
                observation.oos_rate > baseline["oos_rate_threshold"]
                or observation.low_conf_rate > baseline["low_conf_rate_threshold"]
            )
            alerts = alerts + 1 if anomalous and current_champion_window else 0
            counts = Counter(item.prediction.predicted_intent for item in current_window)
            repository.save_monitoring_window(MonitoringMetrics(
                window_id=window_id, start_time=current_window[0].timestamp,
                end_time=event.timestamp, sample_count=window_size,
                ood_rate=observation.oos_rate,
                mean_confidence=sum(item.prediction.confidence for item in current_window)
                / window_size,
                predicted_intent_distribution={key: count / window_size for key, count in counts.items()},
                    trigger_status=("MODEL_TRANSITION" if not current_champion_window else
                                    "DRIFT_ALERT" if anomalous else "STABLE"),
            ))
            selection_started = perf_counter()
            factory = selector_factory or StratifiedReviewSelector
            extra = {}
            if window_encoder is not None:
                from intent_mlops.retraining.cluster_review import ClusterReviewSelector

                factory = ClusterReviewSelector
                extra["embeddings"] = window_encoder([
                    {"event_id": item.event_id, "text": item.text} for item in current_window
                ])
            selection = factory(
                **extra,
                budget=int(selected["review_budget_per_window"]),
                audit_fraction=float(draft["review"]["audit_fraction"]),
                seed=int(settings["seed"]) + window_number,
            ).select([ReviewCandidate.from_prediction(item) for item in current_window])
            window_selection_seconds = perf_counter() - selection_started
            selection_seconds += window_selection_seconds
            repository.enqueue_review_selection(selection, reason="STREAM_STRATIFIED_REVIEW",
                                                created_at=event.timestamp)
            selections.append({"window_id": window_id, "selected_at_sequence": sequence,
                               "selection_seconds": window_selection_seconds,
                               "review_strategy": "cluster" if window_encoder else
                                   "custom" if selector_factory else "ood",
                               **selection.to_dict()})
            observations.append(asdict(observation))
            pending.append((window_number, observation, selection, alerts, list(current_window)))
            current_window = []

        # Wait for the complete selected cohort to mature. Partial early labels would
        # bias the random-audit estimate toward the beginning of a changing window.
        while pending and all(oracle_service.due(item.candidate.sample_id, sequence)
                              for item in pending[0][2].selected):
            number, observation, selection, consecutive, cohort = pending.pop(0)
            reviews = []
            for item in selection.selected:
                candidate = item.candidate
                label = oracle_service.label(candidate.sample_id, sequence)
                result = (ReviewResult.TRUE_OOS if label == "oos" else
                          ReviewResult.EXISTING_INTENT if label in labels else ReviewResult.NEW_INTENT)
                record = ReviewRecord(
                    sample_id=candidate.sample_id, stratum=item.stratum, result=result,
                    source_model_version=candidate.model_version,
                    predicted_label=candidate.predicted_label, resolved_label=label,
                    inclusion_probability=item.inclusion_probability,
                )
                repository.complete_review(candidate.sample_id, label, event.timestamp,
                                           review_result=result)
                resolved.append({**record.to_dict(), "released_at_sequence": sequence,
                                 "review_window_id": observation.window_id})
                reviews.append(record)
                if result == ReviewResult.NEW_INTENT:
                    accumulator.add(record, reviewed_at=event.timestamp, window_sequence=number,
                                    verified_previous_champion=(transition.get('previous_model', protocol["stage1_closed"]["champion"])
                                                                if transition else None))
            if any(item.prediction.model_version != manifest["model_version"] for item in cohort):
                # Old/mixed cohorts still receive delayed labels, but cannot estimate
                # current-champion performance or trigger its retraining policy.
                skipped_legacy_windows.append(observation.window_id)
                continue
            evidence = RetrainEvidence(
                evidence_version="2.0", champion_version=manifest["model_version"],
                dataset_version="stream-development-v1", schema_version=manifest["schema_version"],
                window_id=observation.window_id, request_count=window_size,
                suspicious_request_count=sum(item.is_ood or item.prediction.confidence < threshold
                                             for item in cohort),
                oos_rate=observation.oos_rate, low_conf_rate=observation.low_conf_rate,
                consecutive_alert_windows=consecutive, window_reviews=tuple(reviews),
                new_intent_reviews=accumulator.records(),
                new_intent_age_windows=accumulator.age_windows(current_window_sequence=number),
                requests_since_last_retrain=sequence - (state["last_retrain_sequence"] if state else 0),
                windows_since_last_retrain=max(0, number - (state["last_retrain_window"] if state else 0)),
                last_failed_payload_sha256=state["last_failed_payload"] if state else None,
                training_policy_sha256=canonical_sha256(training_policy),
                monitoring_baseline_sha256=canonical_sha256(baseline),
            )
            decision = policy.decide(evidence, decided_at=event.timestamp)
            write_json(output / "evidence" / f"{observation.window_id}.json", evidence.to_dict())
            decisions.save(decision)
            if decision.action == RetrainAction.RETRAIN_REQUEST and first_request is None:
                first_request = {"at_sequence": sequence, "decision": decision.to_dict()}
                write_json(output / "retrain-decision.json", decision.to_dict())
                materialized = materialize_confirmed_training_rows(
                    public_events=arrived,
                    review_rows=([r.to_dict() for r in accumulator.records()] if transition else resolved),
                    retrain_decision=decision,
                    verified_historical_reviews=accumulator.records() if transition else (),
                )
                write_jsonl(output / "confirmed-new.jsonl", list(materialized.rows))
                write_json(output / "confirmed-new-manifest.json", materialized.manifest)
                if stop_on_retrain:
                    break
        if on_progress:
            on_progress(progress())
        if first_request and stop_on_retrain:
            break
    write_jsonl(output / "resolved-reviews.jsonl", resolved)
    write_jsonl(output / "review-selection.jsonl", selections)
    write_jsonl(output / "monitoring.jsonl", observations)
    summary = {
        "evaluation_mode": "development", "policy_frozen": False,
        "baseline_method": "explicit_development_thresholds_not_fitted",
        "prediction_source": "live_modal_gpu" if live_gateway else "frozen_gpu_batch",
        "confidence_kind": manifest["confidence_kind"],
        "stream_manifest_sha256": (live_gateway.manifest_sha256 if live_gateway
                                   else sha256_file(bundle / "stream_manifest.json")),
        "oracle_sha256": sha256_file(oracle), "events_processed": processed,
        "session_events_processed": processed - offset,
        "continuation_protocol_sha256": continuation["protocol_sha256"] if continuation else None,
        "policy_prospectively_locked": continuation is not None,
        "review_samples_selected": sum(len(row["selected"]) for row in selections),
        "review_samples_resolved": len(resolved),
        "review_samples_pending": sum(len(row["selected"]) for row in selections) - len(resolved),
        "new_intent_counts": accumulator.counts(), "first_retrain_request": first_request,
        "training_jobs_launched": 0, "gpu_minutes_training": None,
        "unclosed_window_events": len(current_window),
        "inference_error": inference_error,
        "stop_on_retrain": stop_on_retrain,
        "review_strategy": "cluster" if window_encoder else "custom" if selector_factory else "ood",
        "review_selection_seconds": selection_seconds,
        "champion_version": manifest["model_version"],
        "legacy_windows_excluded_from_policy": skipped_legacy_windows,
    }
    write_json(output / "summary.json", summary)
    return summary
