"""Live sliding-window monitoring and retrain-policy evaluation over Luma SQLite."""
from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import MonitoringMetrics, PredictionEvent
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.decision_store import RetrainDecisionStore
from intent_mlops.retraining.evidence import (
    RetrainEvidence,
    ReviewRecord,
    ReviewResult,
    ReviewStratum,
    canonical_sha256,
)
from intent_mlops.retraining.monitoring import (
    MonitoringBaselineStore,
    WindowObservation,
    assess_window,
)
from intent_mlops.retraining.policy import FrozenRetrainPolicy, RetrainAction, RetrainDecision

IN_FLIGHT_JOB_STATUSES = frozenset({"PENDING", "RUNNING", "TRAINING", "EVALUATING", "SNAPSHOT_READY"})


def default_live_retrain_policy(
    *,
    window_size: int = 250,
    min_train_samples_per_new_intent: int = 5,
    min_total_new_train_samples: int = 20,
    cooldown_windows: int = 1,
    min_requests_since_last_retrain: int = 500,
    max_ready_wait_windows: int = 4,
    unsupported_traffic_threshold: float = 0.05,
    alert_persistence_windows: int = 2,
    review_budget_per_window: int = 50,
    low_confidence_threshold: float = 0.50,
) -> dict[str, Any]:
    """Return a valid frozen task-free retrain policy for live Luma operation."""
    return {
        "policy_id": "luma-live-task-free-retrain-v1",
        "status": "frozen",
        "scope": "task_free_stream",
        "selected": {
            "window_size": window_size,
            "alert_persistence_windows": alert_persistence_windows,
            "review_budget_per_window": review_budget_per_window,
            "min_train_samples_per_new_intent": min_train_samples_per_new_intent,
            "min_total_new_train_samples": min_total_new_train_samples,
            "unsupported_traffic_threshold": unsupported_traffic_threshold,
            "max_ready_wait_windows": max_ready_wait_windows,
            "cooldown_windows": cooldown_windows,
            "min_requests_since_last_retrain": min_requests_since_last_retrain,
        },
        "monitoring": {
            "low_confidence_threshold": low_confidence_threshold,
            "fallback_oos_rate_threshold": 0.08,
            "fallback_low_conf_rate_threshold": 0.08,
        },
        "review": {
            "selector": "top_ood_plus_random_audit",
            "audit_fraction": 0.25,
            "performance_metrics_source": "random_audit_only",
        },
        "traffic_estimation": {
            "method": "random_audit_ipw_hajek_wilson",
            "confidence": 0.95,
            "decision_statistic": "lower",
            "min_random_audit_reviews": 20,
        },
        "performance": {"enabled": False, "max_known_macro_f1_drop": 0.02},
        "recalibration_trigger": {
            "min_random_audit_reviews": 30,
            "min_existing_intent_fraction": 0.80,
            "min_known_accuracy": 0.95,
        },
    }


def _row_to_review_record(row: dict[str, Any]) -> ReviewRecord:
    stratum = ReviewStratum(row.get("selection_stratum") or ReviewStratum.DISCOVERY)
    result = ReviewResult(row["review_result"])
    inclusion = row.get("inclusion_probability")
    if stratum == ReviewStratum.RANDOM_AUDIT and inclusion is None:
        inclusion = 1.0
    resolved = row.get("resolved_label") or row.get("human_label")
    return ReviewRecord(
        sample_id=str(row["event_id"]),
        stratum=stratum,
        result=result,
        source_model_version=str(row["model_version"]),
        predicted_label=str(row["predicted_intent"]),
        resolved_label=str(resolved) if resolved else None,
        inclusion_probability=float(inclusion) if inclusion is not None else None,
    )


@dataclass(frozen=True)
class LiveMonitorStepResult:
    window_id: str
    window_sequence: int
    metrics: MonitoringMetrics
    decision: RetrainDecision
    decision_path: Path
    accumulated_new_intents: dict[str, int]


class LiveMonitoringPipeline:
    """Evaluates non-overlapping 250-request windows from Luma SQLite against RetrainPolicy."""

    def __init__(
        self,
        repository: SQLiteRepository,
        state_dir: str | Path,
        *,
        champion_version: str,
        schema_version: str,
        dataset_version: str = "luma-live-v1",
        policy: FrozenRetrainPolicy | None = None,
        training_policy_sha256: str | None = None,
        ood_rate_fallback: float = 0.08,
        low_conf_rate_fallback: float = 0.08,
    ):
        self.repository = repository
        self.state_dir = Path(state_dir)
        self.champion_version = champion_version
        self.schema_version = schema_version
        self.dataset_version = dataset_version
        self.policy = policy or FrozenRetrainPolicy.from_policy(default_live_retrain_policy())
        self.training_policy_sha256 = training_policy_sha256 or canonical_sha256(
            {"champion_version": champion_version, "schema_version": schema_version}
        )
        self.ood_rate_fallback = ood_rate_fallback
        self.low_conf_rate_fallback = low_conf_rate_fallback
        self.cursor_path = self.state_dir / "live-monitor-cursor.json"
        self.accumulator = NewIntentAccumulatorStore(self.state_dir / "new-intent-accumulator.json")
        self.baseline_store = MonitoringBaselineStore(self.state_dir / "monitoring-baselines.json")
        self.decision_store = RetrainDecisionStore(self.state_dir / "retrain-decisions")

    def _read_cursor(self) -> dict[str, Any]:
        if not self.cursor_path.exists():
            return {
                "champion_version": self.champion_version,
                "dataset_version": self.dataset_version,
                "last_rowid": 0,
                "window_sequence": 0,
                "consecutive_alert_windows": 0,
                "requests_since_last_retrain": 0,
                "windows_since_last_retrain": 0,
                "last_failed_payload_sha256": None,
                "verified_previous_champion": None,
            }
        state = json.loads(self.cursor_path.read_text(encoding="utf-8"))
        if state.get("champion_version") != self.champion_version:
            state["verified_previous_champion"] = state.get("champion_version")
            state["champion_version"] = self.champion_version
            state["dataset_version"] = self.dataset_version
            state["consecutive_alert_windows"] = 0
            state["requests_since_last_retrain"] = 0
            state["windows_since_last_retrain"] = 0
            state["last_failed_payload_sha256"] = None
            self._write_cursor(state)
        return state

    def _write_cursor(self, state: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cursor_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.cursor_path)

    def record_retrain_outcome(
        self,
        *,
        promoted: bool,
        payload_sha256: str | None = None,
        new_champion_version: str | None = None,
        supported_intents: list[str] | None = None,
        dataset_version: str | None = None,
    ) -> None:
        cursor = self._read_cursor()
        if promoted and new_champion_version and supported_intents:
            self.accumulator.rollover_after_promotion(
                new_champion_version=new_champion_version,
                promoted_at=datetime.now(UTC).isoformat(),
                supported_intents=supported_intents,
            )
            self.baseline_store.require_new_baseline(new_champion_version)
            cursor["verified_previous_champion"] = cursor["champion_version"]
            cursor["champion_version"] = new_champion_version
            if dataset_version:
                cursor["dataset_version"] = dataset_version
            cursor["requests_since_last_retrain"] = 0
            cursor["windows_since_last_retrain"] = 0
            cursor["consecutive_alert_windows"] = 0
            cursor["last_failed_payload_sha256"] = None
        else:
            cursor["last_failed_payload_sha256"] = payload_sha256
        self._write_cursor(cursor)

    def sync_reviewed_new_intents(self, *, window_sequence: int) -> int:
        cursor = self._read_cursor()
        rows = self.repository.list_reviewed_records(
            model_version=self.champion_version,
            review_result=ReviewResult.NEW_INTENT.value,
        )
        added = 0
        for row in rows:
            record = _row_to_review_record(row)
            reviewed_at = str(row.get("reviewed_at") or row.get("created_at") or datetime.now(UTC).isoformat())
            if self.accumulator.add(
                record,
                reviewed_at=reviewed_at,
                window_sequence=window_sequence,
                verified_previous_champion=cursor.get("verified_previous_champion"),
            ):
                added += 1
        return added

    def _assess_observation(
        self,
        observation: WindowObservation,
        previous_consecutive: int,
    ) -> tuple[bool, int, str]:
        baseline = self.baseline_store.active()
        if baseline is not None and baseline.champion_version == self.champion_version:
            assessment = assess_window(
                observation,
                baseline,
                previous_consecutive_alerts=previous_consecutive,
            )
            return assessment.anomalous, assessment.consecutive_alert_windows, assessment.baseline_sha256
        anomalous = (
            observation.oos_rate > self.ood_rate_fallback
            or observation.low_conf_rate > self.low_conf_rate_fallback
        )
        consecutive = previous_consecutive + 1 if anomalous else 0
        baseline_sha = canonical_sha256(
            {
                "fallback": True,
                "champion_version": self.champion_version,
                "oos_rate_threshold": self.ood_rate_fallback,
                "low_conf_rate_threshold": self.low_conf_rate_fallback,
            }
        )
        return anomalous, consecutive, baseline_sha



    def evaluate_next_window(
        self,
        *,
        training_budget_available: bool = True,
        now: str | None = None,
    ) -> LiveMonitorStepResult | None:
        policy_body = self.policy.envelope["policy"]
        window_size = int(policy_body["selected"]["window_size"])
        low_conf_threshold = float(policy_body.get("monitoring", {}).get("low_confidence_threshold", 0.50))

        cursor = self._read_cursor()
        rows = self.repository.list_prediction_events_after(
            model_version=self.champion_version,
            after_rowid=int(cursor["last_rowid"]),
            limit=window_size,
        )
        if len(rows) < window_size:
            return None

        last_rowid = rows[-1][0]
        events: list[PredictionEvent] = [event for _, event in rows]
        window_seq = int(cursor["window_sequence"]) + 1
        window_id = f"luma-w{window_seq:05d}"

        self.sync_reviewed_new_intents(window_sequence=window_seq)
        observation = WindowObservation.from_events(
            window_id, events, low_confidence_threshold=low_conf_threshold,
        )
        anomalous, consecutive_alerts, baseline_sha = self._assess_observation(
            observation, int(cursor["consecutive_alert_windows"]),
        )
        window_reviews = tuple(
            _row_to_review_record(r)
            for r in self.repository.list_reviewed_records(
                model_version=self.champion_version,
                event_ids=[event.event_id for event in events],
            )
        )
        suspicious_count = sum(
            event.is_ood or event.prediction.confidence < low_conf_threshold for event in events
        )
        requests_since = int(cursor["requests_since_last_retrain"]) + window_size
        windows_since = int(cursor["windows_since_last_retrain"]) + 1
        evidence = RetrainEvidence(
            evidence_version="2.0",
            champion_version=self.champion_version,
            dataset_version=str(cursor["dataset_version"]),
            schema_version=self.schema_version,
            window_id=window_id,
            request_count=window_size,
            suspicious_request_count=suspicious_count,
            oos_rate=observation.oos_rate,
            low_conf_rate=observation.low_conf_rate,
            consecutive_alert_windows=consecutive_alerts,
            window_reviews=window_reviews,
            new_intent_reviews=self.accumulator.records(),
            new_intent_age_windows=self.accumulator.age_windows(current_window_sequence=window_seq),
            requests_since_last_retrain=requests_since,
            windows_since_last_retrain=windows_since,
            training_policy_sha256=self.training_policy_sha256,
            monitoring_baseline_sha256=baseline_sha,
            candidate_in_flight=self._has_in_flight_job(),
            training_budget_available=training_budget_available,
            last_failed_payload_sha256=cursor.get("last_failed_payload_sha256"),
        )
        decision = self.policy.decide(evidence, decided_at=now or datetime.now(UTC).isoformat())
        decision_path = self.decision_store.save(decision)
        intent_counts = Counter(event.prediction.predicted_intent for event in events)
        metrics = MonitoringMetrics(
            window_id=window_id,
            start_time=events[0].timestamp,
            end_time=events[-1].timestamp,
            sample_count=window_size,
            ood_rate=observation.oos_rate,
            mean_confidence=sum(e.prediction.confidence for e in events) / window_size,
            predicted_intent_distribution={k: v / window_size for k, v in sorted(intent_counts.items())},
            change_point=anomalous,
            trigger_status=decision.action.value,
        )
        self.repository.save_monitoring_window(metrics)
        cursor.update(
            {
                "last_rowid": last_rowid,
                "window_sequence": window_seq,
                "consecutive_alert_windows": consecutive_alerts,
                "requests_since_last_retrain": requests_since,
                "windows_since_last_retrain": windows_since,
            }
        )
        self._write_cursor(cursor)
        return LiveMonitorStepResult(
            window_id=window_id,
            window_sequence=window_seq,
            metrics=metrics,
            decision=decision,
            decision_path=decision_path,
            accumulated_new_intents=self.accumulator.counts(),
        )

    def evaluate_all_pending_windows(
        self, *, training_budget_available: bool = True,
    ) -> list[LiveMonitorStepResult]:
        results: list[LiveMonitorStepResult] = []
        while True:
            step = self.evaluate_next_window(training_budget_available=training_budget_available)
            if step is None:
                break
            results.append(step)
            if step.decision.action == RetrainAction.RETRAIN_REQUEST:
                break
        return results

    def _has_in_flight_job(self) -> bool:
        jobs = self.repository.list_retrain_jobs(limit=25)
        return any(str(job.get("status", "")).upper() in IN_FLIGHT_JOB_STATUSES for job in jobs)

