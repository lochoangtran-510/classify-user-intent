from __future__ import annotations

import random
from dataclasses import dataclass

from intent_mlops.retraining.evidence import RetrainProtocolError


@dataclass(frozen=True)
class KnownAuditPrediction:
    sample_id: str
    true_label: str
    predicted_label: str
    inclusion_probability: float

    def __post_init__(self) -> None:
        if not self.sample_id or not self.true_label or not self.predicted_label:
            raise RetrainProtocolError("audit prediction fields must not be empty")
        if not 0.0 < self.inclusion_probability <= 1.0:
            raise RetrainProtocolError("audit inclusion probability must be in (0, 1]")


@dataclass(frozen=True)
class PerformanceDeltaEstimate:
    baseline_macro_f1: float
    recent_macro_f1: float
    delta: float
    lower: float
    upper: float
    confidence: float
    resamples: int


def independent_audit_macro_f1_delta(
    baseline: list[KnownAuditPrediction],
    recent: list[KnownAuditPrediction],
    *,
    labels: list[str],
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    minimum_samples_per_label: int = 2,
) -> PerformanceDeltaEstimate:
    """Independent stratified bootstrap for two random-audit time periods."""
    if resamples < 100:
        raise RetrainProtocolError("performance bootstrap needs at least 100 resamples")
    if not 0.5 < confidence < 1.0:
        raise RetrainProtocolError("confidence must be between 0.5 and 1.0")
    expected = set(labels)
    if not expected or len(expected) != len(labels):
        raise RetrainProtocolError("known label registry must be unique and non-empty")
    baseline_groups = _group_by_label(baseline, expected, minimum_samples_per_label)
    recent_groups = _group_by_label(recent, expected, minimum_samples_per_label)
    baseline_point = _weighted_macro_f1(baseline, labels)
    recent_point = _weighted_macro_f1(recent, labels)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        baseline_sample = _stratified_resample(baseline_groups, rng)
        recent_sample = _stratified_resample(recent_groups, rng)
        deltas.append(
            _weighted_macro_f1(recent_sample, labels) - _weighted_macro_f1(baseline_sample, labels)
        )
    deltas.sort()
    alpha = (1.0 - confidence) / 2.0
    return PerformanceDeltaEstimate(
        baseline_macro_f1=baseline_point,
        recent_macro_f1=recent_point,
        delta=recent_point - baseline_point,
        lower=_quantile(deltas, alpha),
        upper=_quantile(deltas, 1.0 - alpha),
        confidence=confidence,
        resamples=resamples,
    )


def _group_by_label(
    rows: list[KnownAuditPrediction],
    labels: set[str],
    minimum_samples: int,
) -> dict[str, list[KnownAuditPrediction]]:
    identifiers = [row.sample_id for row in rows]
    if len(identifiers) != len(set(identifiers)):
        raise RetrainProtocolError("audit period contains duplicate sample IDs")
    unknown = sorted({row.true_label for row in rows} - labels)
    if unknown:
        raise RetrainProtocolError("audit period contains unknown labels")
    groups = {label: [] for label in sorted(labels)}
    for row in rows:
        groups[row.true_label].append(row)
    insufficient = [label for label, values in groups.items() if len(values) < minimum_samples]
    if insufficient:
        raise RetrainProtocolError(
            "insufficient audit coverage for labels: " + ", ".join(insufficient)
        )
    return groups


def _stratified_resample(
    groups: dict[str, list[KnownAuditPrediction]], rng: random.Random
) -> list[KnownAuditPrediction]:
    return [rng.choice(values) for values in groups.values() for _ in range(len(values))]


def _weighted_macro_f1(rows: list[KnownAuditPrediction], labels: list[str]) -> float:
    per_label: list[float] = []
    for label in labels:
        tp = fp = fn = 0.0
        for row in rows:
            weight = 1.0 / row.inclusion_probability
            tp += weight * (row.true_label == label and row.predicted_label == label)
            fp += weight * (row.true_label != label and row.predicted_label == label)
            fn += weight * (row.true_label == label and row.predicted_label != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_label.append(
            2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return sum(per_label) / len(per_label)


def _quantile(values: list[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight
