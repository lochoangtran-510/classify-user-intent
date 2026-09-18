from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from statistics import NormalDist
from typing import Any


class RetrainProtocolError(ValueError):
    """Raised when retraining evidence crosses an experimental boundary."""


class ReviewStratum(StrEnum):
    DISCOVERY = "DISCOVERY"
    RANDOM_AUDIT = "RANDOM_AUDIT"


class ReviewResult(StrEnum):
    EXISTING_INTENT = "EXISTING_INTENT"
    TRUE_OOS = "TRUE_OOS"
    NEW_INTENT = "NEW_INTENT"


@dataclass(frozen=True)
class ReviewRecord:
    sample_id: str
    stratum: ReviewStratum
    result: ReviewResult
    source_model_version: str
    predicted_label: str | None = None
    resolved_label: str | None = None
    inclusion_probability: float | None = None

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise RetrainProtocolError("review sample_id must not be empty")
        if not self.source_model_version.strip():
            raise RetrainProtocolError("review source_model_version must not be empty")
        if self.result in {
            ReviewResult.EXISTING_INTENT,
            ReviewResult.NEW_INTENT,
        } and (not self.resolved_label or not self.resolved_label.strip()):
            raise RetrainProtocolError(f"{self.result} review requires a resolved label")
        if self.stratum == ReviewStratum.RANDOM_AUDIT:
            if self.inclusion_probability is None:
                raise RetrainProtocolError("random-audit review requires an inclusion probability")
            if not 0.0 < self.inclusion_probability <= 1.0:
                raise RetrainProtocolError("audit inclusion probability must be in (0, 1]")

    @property
    def known_prediction_correct(self) -> bool | None:
        if self.result != ReviewResult.EXISTING_INTENT:
            return None
        if self.predicted_label is None or self.resolved_label is None:
            return None
        return self.predicted_label == self.resolved_label

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ReviewRecord:
        try:
            return cls(
                sample_id=str(value["sample_id"]),
                stratum=ReviewStratum(value["stratum"]),
                result=ReviewResult(value["result"]),
                source_model_version=str(value["source_model_version"]),
                predicted_label=_optional_string(value.get("predicted_label")),
                resolved_label=_optional_string(value.get("resolved_label")),
                inclusion_probability=_optional_float(value.get("inclusion_probability")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RetrainProtocolError("invalid review record") from exc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UnsupportedTrafficEstimate:
    """Design-weighted prevalence estimate from the random-audit stratum only."""

    point: float
    lower: float
    upper: float
    audit_samples: int
    effective_samples: float
    method: str = "random_audit_ipw_hajek_wilson"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FORBIDDEN_CONTROLLER_FIELDS = frozenset(
    {
        "transition",
        "stage",
        "stage_id",
        "phase",
        "future_intent_count",
        "remaining_future_intents",
        "hidden_ground_truth",
        "expected_stage_size",
    }
)


@dataclass(frozen=True)
class RetrainEvidence:
    """Task-free evidence available to the deployed retrain controller.

    ``window_reviews`` is the probability/audit sample for the current monitoring
    window. ``new_intent_reviews`` is the accumulated, confirmed training evidence.
    Benchmark stage and hidden future-label information are deliberately absent.
    """

    evidence_version: str
    champion_version: str
    dataset_version: str
    schema_version: str
    window_id: str
    request_count: int
    suspicious_request_count: int
    oos_rate: float
    low_conf_rate: float
    consecutive_alert_windows: int
    window_reviews: tuple[ReviewRecord, ...]
    new_intent_reviews: tuple[ReviewRecord, ...]
    new_intent_age_windows: dict[str, int]
    requests_since_last_retrain: int
    windows_since_last_retrain: int
    training_policy_sha256: str
    monitoring_baseline_sha256: str
    candidate_in_flight: bool = False
    training_budget_available: bool = True
    performance_delta_lcb: float | None = None
    performance_evidence_source: ReviewStratum | None = None
    last_failed_payload_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "evidence_version",
            "champion_version",
            "dataset_version",
            "schema_version",
            "window_id",
            "training_policy_sha256",
            "monitoring_baseline_sha256",
        ):
            if not str(getattr(self, name)).strip():
                raise RetrainProtocolError(f"{name} must not be empty")
        for name in (
            "request_count",
            "suspicious_request_count",
            "consecutive_alert_windows",
            "requests_since_last_retrain",
            "windows_since_last_retrain",
        ):
            if int(getattr(self, name)) < 0:
                raise RetrainProtocolError(f"{name} must be non-negative")
        if self.request_count <= 0:
            raise RetrainProtocolError("request_count must be positive")
        if self.suspicious_request_count > self.request_count:
            raise RetrainProtocolError("suspicious_request_count cannot exceed request_count")
        for name in ("oos_rate", "low_conf_rate"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise RetrainProtocolError(f"{name} must be between zero and one")
        if self.performance_delta_lcb is not None and not math.isfinite(self.performance_delta_lcb):
            raise RetrainProtocolError("performance_delta_lcb must be finite")
        if self.performance_delta_lcb is not None and (
            self.performance_evidence_source != ReviewStratum.RANDOM_AUDIT
        ):
            raise RetrainProtocolError(
                "performance degradation must be estimated from random-audit reviews"
            )
        _validate_review_group(
            self.window_reviews,
            champion_version=self.champion_version,
            name="window review evidence",
        )
        _validate_review_group(
            self.new_intent_reviews,
            champion_version=self.champion_version,
            name="new-intent evidence",
            allow_historical=True,
        )
        if any(record.result != ReviewResult.NEW_INTENT for record in self.new_intent_reviews):
            raise RetrainProtocolError(
                "new_intent_reviews may contain only confirmed NEW_INTENT records"
            )
        counts = self.samples_per_new_intent
        if set(self.new_intent_age_windows) != set(counts):
            raise RetrainProtocolError(
                "new_intent_age_windows must cover exactly the accumulated new intents"
            )
        if any(int(age) < 0 for age in self.new_intent_age_windows.values()):
            raise RetrainProtocolError("new-intent ages must be non-negative")
        if self.performance_delta_lcb is not None and not self.audit_reviews:
            raise RetrainProtocolError(
                "performance degradation requires current-window random-audit reviews"
            )

    @property
    def suspicious_rate(self) -> float:
        return self.suspicious_request_count / self.request_count

    @property
    def audit_reviews(self) -> tuple[ReviewRecord, ...]:
        return tuple(
            record for record in self.window_reviews if record.stratum == ReviewStratum.RANDOM_AUDIT
        )

    @property
    def samples_per_new_intent(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.new_intent_reviews:
            label = str(record.resolved_label)
            counts[label] = counts.get(label, 0) + 1
        return dict(sorted(counts.items()))

    def estimate_unsupported_traffic(
        self, *, confidence: float = 0.95
    ) -> UnsupportedTrafficEstimate | None:
        return estimate_unsupported_traffic(self.audit_reviews, confidence=confidence)

    @property
    def audit_known_fraction(self) -> float | None:
        return _weighted_audit_fraction(
            self.audit_reviews,
            lambda record: record.result == ReviewResult.EXISTING_INTENT,
        )

    @property
    def audit_known_accuracy(self) -> float | None:
        known = tuple(
            record for record in self.audit_reviews if record.known_prediction_correct is not None
        )
        return _weighted_audit_fraction(known, lambda record: bool(record.known_prediction_correct))

    @property
    def retrain_payload_sha256(self) -> str:
        """Hash only data that changes a retry, not counters or wall-clock state."""
        payload = {
            "champion_version": self.champion_version,
            "dataset_version": self.dataset_version,
            "schema_version": self.schema_version,
            "training_policy_sha256": self.training_policy_sha256,
            "new_intent_reviews": [
                record.to_dict()
                for record in sorted(self.new_intent_reviews, key=lambda item: item.sample_id)
            ],
        }
        return canonical_sha256(payload)

    @property
    def evidence_sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_version": self.evidence_version,
            "champion_version": self.champion_version,
            "dataset_version": self.dataset_version,
            "schema_version": self.schema_version,
            "window_id": self.window_id,
            "request_count": self.request_count,
            "suspicious_request_count": self.suspicious_request_count,
            "oos_rate": self.oos_rate,
            "low_conf_rate": self.low_conf_rate,
            "consecutive_alert_windows": self.consecutive_alert_windows,
            "window_reviews": [record.to_dict() for record in self.window_reviews],
            "new_intent_reviews": [record.to_dict() for record in self.new_intent_reviews],
            "new_intent_age_windows": dict(sorted(self.new_intent_age_windows.items())),
            "requests_since_last_retrain": self.requests_since_last_retrain,
            "windows_since_last_retrain": self.windows_since_last_retrain,
            "training_policy_sha256": self.training_policy_sha256,
            "monitoring_baseline_sha256": self.monitoring_baseline_sha256,
            "candidate_in_flight": self.candidate_in_flight,
            "training_budget_available": self.training_budget_available,
            "performance_delta_lcb": self.performance_delta_lcb,
            "performance_evidence_source": self.performance_evidence_source,
            "last_failed_payload_sha256": self.last_failed_payload_sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> RetrainEvidence:
        leaked = sorted(FORBIDDEN_CONTROLLER_FIELDS & set(value))
        if leaked:
            raise RetrainProtocolError(
                "task-boundary or hidden-ground-truth fields leaked into retrain evidence: "
                + ", ".join(leaked)
            )
        required = {
            "evidence_version",
            "champion_version",
            "dataset_version",
            "schema_version",
            "window_id",
            "request_count",
            "suspicious_request_count",
            "oos_rate",
            "low_conf_rate",
            "consecutive_alert_windows",
            "window_reviews",
            "new_intent_reviews",
            "new_intent_age_windows",
            "requests_since_last_retrain",
            "windows_since_last_retrain",
            "training_policy_sha256",
            "monitoring_baseline_sha256",
        }
        missing = sorted(required - set(value))
        if missing:
            raise RetrainProtocolError("retrain evidence is missing: " + ", ".join(missing))
        window_reviews = value["window_reviews"]
        new_intent_reviews = value["new_intent_reviews"]
        ages = value["new_intent_age_windows"]
        if not isinstance(window_reviews, list) or not isinstance(new_intent_reviews, list):
            raise RetrainProtocolError("review evidence must be JSON arrays")
        if not isinstance(ages, dict):
            raise RetrainProtocolError("new_intent_age_windows must be a JSON object")
        try:
            return cls(
                evidence_version=str(value["evidence_version"]),
                champion_version=str(value["champion_version"]),
                dataset_version=str(value["dataset_version"]),
                schema_version=str(value["schema_version"]),
                window_id=str(value["window_id"]),
                request_count=int(value["request_count"]),
                suspicious_request_count=int(value["suspicious_request_count"]),
                oos_rate=float(value["oos_rate"]),
                low_conf_rate=float(value["low_conf_rate"]),
                consecutive_alert_windows=int(value["consecutive_alert_windows"]),
                window_reviews=tuple(ReviewRecord.from_dict(row) for row in window_reviews),
                new_intent_reviews=tuple(ReviewRecord.from_dict(row) for row in new_intent_reviews),
                new_intent_age_windows={str(label): int(age) for label, age in ages.items()},
                requests_since_last_retrain=int(value["requests_since_last_retrain"]),
                windows_since_last_retrain=int(value["windows_since_last_retrain"]),
                training_policy_sha256=str(value["training_policy_sha256"]),
                monitoring_baseline_sha256=str(value["monitoring_baseline_sha256"]),
                candidate_in_flight=bool(value.get("candidate_in_flight", False)),
                training_budget_available=bool(value.get("training_budget_available", True)),
                performance_delta_lcb=_optional_float(value.get("performance_delta_lcb")),
                performance_evidence_source=(
                    ReviewStratum(value["performance_evidence_source"])
                    if value.get("performance_evidence_source") is not None
                    else None
                ),
                last_failed_payload_sha256=_optional_string(
                    value.get("last_failed_payload_sha256")
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, RetrainProtocolError):
                raise
            raise RetrainProtocolError("invalid retrain evidence") from exc


def estimate_unsupported_traffic(
    audit_reviews: tuple[ReviewRecord, ...], *, confidence: float = 0.95
) -> UnsupportedTrafficEstimate | None:
    """Estimate P(NEW_INTENT) without using targeted discovery reviews.

    The point estimate is the Hajek normalized inverse-probability estimate. A
    Wilson interval with Kish effective sample size is used as a conservative,
    dependency-free approximation for the Stage-1 controller study.
    """
    if not audit_reviews:
        return None
    if not 0.5 < confidence < 1.0:
        raise RetrainProtocolError("traffic-estimate confidence must be in (0.5, 1)")
    if any(record.stratum != ReviewStratum.RANDOM_AUDIT for record in audit_reviews):
        raise RetrainProtocolError("unsupported-traffic estimate accepts random audit only")
    weights = [1.0 / float(record.inclusion_probability) for record in audit_reviews]
    weight_sum = sum(weights)
    estimate = (
        sum(
            weight
            for record, weight in zip(audit_reviews, weights, strict=True)
            if record.result == ReviewResult.NEW_INTENT
        )
        / weight_sum
    )
    effective_n = weight_sum * weight_sum / sum(weight * weight for weight in weights)
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    denominator = 1.0 + z * z / effective_n
    centre = estimate + z * z / (2.0 * effective_n)
    spread = z * math.sqrt(
        estimate * (1.0 - estimate) / effective_n + z * z / (4.0 * effective_n * effective_n)
    )
    return UnsupportedTrafficEstimate(
        point=estimate,
        lower=max(0.0, (centre - spread) / denominator),
        upper=min(1.0, (centre + spread) / denominator),
        audit_samples=len(audit_reviews),
        effective_samples=effective_n,
    )


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _validate_review_group(
    reviews: tuple[ReviewRecord, ...], *, champion_version: str, name: str,
    allow_historical: bool = False
) -> None:
    sample_ids = [record.sample_id for record in reviews]
    if len(sample_ids) != len(set(sample_ids)):
        raise RetrainProtocolError(f"{name} contains duplicate sample IDs")
    wrong_model = [
        record.sample_id for record in reviews if record.source_model_version != champion_version
    ]
    # Historical confirmed labels remain training evidence after promotion.
    # Current-window audit/performance still requires the current champion.
    if wrong_model and not allow_historical:
        raise RetrainProtocolError(f"{name} mixes champion versions: " + ", ".join(wrong_model[:3]))


def _weighted_audit_fraction(reviews: tuple[ReviewRecord, ...], predicate) -> float | None:
    if not reviews:
        return None
    weights = [1.0 / float(record.inclusion_probability) for record in reviews]
    numerator = sum(
        weight for record, weight in zip(reviews, weights, strict=True) if predicate(record)
    )
    return numerator / sum(weights)


def _optional_string(value: Any) -> str | None:
    return str(value) if value is not None else None


def _optional_float(value: Any) -> float | None:
    return float(value) if value is not None else None
