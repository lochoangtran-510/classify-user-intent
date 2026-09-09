from __future__ import annotations

from collections import Counter
from dataclasses import replace
from uuid import uuid4

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import MonitoringMetrics, PredictionEvent


class WindowMonitor:
    def evaluate(self, events: list[PredictionEvent]) -> MonitoringMetrics:
        if not events:
            raise ValueError("monitoring window must contain at least one event")

        sample_count = len(events)
        intent_counts = Counter(event.prediction.predicted_intent for event in events)
        distribution = {
            intent: count / sample_count for intent, count in sorted(intent_counts.items())
        }
        return MonitoringMetrics(
            window_id=str(uuid4()),
            start_time=events[0].timestamp,
            end_time=events[-1].timestamp,
            sample_count=sample_count,
            ood_rate=sum(event.is_ood for event in events) / sample_count,
            mean_confidence=sum(event.prediction.confidence for event in events) / sample_count,
            predicted_intent_distribution=distribution,
        )


class TriggerEngine:
    def __init__(self, minimum_samples: int, ood_rate_threshold: float):
        self.minimum_samples = minimum_samples
        self.ood_rate_threshold = ood_rate_threshold

    def reasons(self, metrics: MonitoringMetrics) -> tuple[str, ...]:
        if metrics.sample_count < self.minimum_samples:
            return ()

        reasons: list[str] = []
        if metrics.ood_rate >= self.ood_rate_threshold:
            reasons.append("HIGH_OOD_RATE")
        if metrics.change_point:
            reasons.append("CHANGE_POINT")
        if metrics.performance_drop is not None and metrics.performance_drop > 0:
            reasons.append("PERFORMANCE_DROP")
        return tuple(reasons)


class MonitoringService:
    def __init__(
        self,
        repository: SQLiteRepository,
        monitor: WindowMonitor,
        trigger_engine: TriggerEngine,
        window_size: int,
    ):
        self.repository = repository
        self.monitor = monitor
        self.trigger_engine = trigger_engine
        self.window_size = window_size

    def process_latest_window(self) -> tuple[MonitoringMetrics, tuple[str, ...]]:
        events = self.repository.list_prediction_events(limit=self.window_size)
        metrics = self.monitor.evaluate(events)
        reasons = self.trigger_engine.reasons(metrics)
        metrics = replace(metrics, trigger_status="DRIFT_ALERT" if reasons else "STABLE")
        self.repository.save_monitoring_window(metrics)
        return metrics, reasons
