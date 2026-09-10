from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class LifecycleState(StrEnum):
    STABLE = "STABLE"
    DRIFT_ALERT = "DRIFT_ALERT"
    LABELING = "LABELING"
    NEW_INTENT_CONFIRMED = "NEW_INTENT_CONFIRMED"
    RETRAIN_QUEUED = "RETRAIN_QUEUED"
    TRAINING = "TRAINING"
    EVALUATING = "EVALUATING"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    DEPLOYED = "DEPLOYED"
    ROLLBACK = "ROLLBACK"


@dataclass(frozen=True)
class PredictionResult:
    predicted_domain: str
    predicted_intent: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str
    schema_version: str
    latency_ms: float | None = 0.0
    detector_score: float | None = None
    server_latency_ms: float | None = None
    cold_start: bool | None = None


@dataclass(frozen=True)
class PredictionEvent:
    event_id: str
    timestamp: str
    text: str
    prediction: PredictionResult
    ood_score: float
    is_ood: bool
    review_status: str = "PENDING"


@dataclass(frozen=True)
class MonitoringMetrics:
    window_id: str
    start_time: str
    end_time: str
    sample_count: int
    ood_rate: float
    mean_confidence: float
    predicted_intent_distribution: dict[str, float]
    covariate_drift_score: float | None = None
    change_point: bool = False
    performance_drop: float | None = None
    trigger_status: str = "STABLE"


@dataclass(frozen=True)
class ModelMetrics:
    macro_f1: float
    old_intent_f1: float
    new_intent_f1: float
    harmonic_f1: float
    ood_auroc: float
    ood_fpr95: float
    forgetting: float
    training_time_sec: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class QualityGateDecision:
    accepted: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class RegisteredModel:
    version: str
    run_id: str
    artifact_uri: str
    status: str
    metrics: ModelMetrics
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrainingOutcome:
    job_id: str
    status: str
    quality_gate: QualityGateDecision
    registered_model: RegisteredModel | None = None
    deployment: dict[str, Any] | None = None
