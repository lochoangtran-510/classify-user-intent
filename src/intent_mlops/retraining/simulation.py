from __future__ import annotations

import itertools
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from intent_mlops.retraining.evidence import (
    RetrainEvidence,
    RetrainProtocolError,
    ReviewRecord,
    ReviewResult,
    canonical_sha256,
)
from intent_mlops.retraining.policy import FrozenRetrainPolicy, RetrainAction
from intent_mlops.retraining.review_selection import (
    ReviewCandidate,
    StratifiedReviewSelector,
)


class ArrivalPattern(StrEnum):
    ABRUPT = "abrupt"
    GRADUAL = "gradual"
    BURSTY = "bursty"


class FrequencyShape(StrEnum):
    UNIFORM = "uniform"
    LONG_TAIL = "long_tail"


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    active_new_intents: int
    new_traffic_mass: float
    arrival: ArrivalPattern
    frequency: FrequencyShape
    request_count: int = 4_000
    true_oos_mass: float = 0.05
    seed: int = 42

    def __post_init__(self) -> None:
        if self.active_new_intents < 0:
            raise RetrainProtocolError("active_new_intents must be non-negative")
        if self.request_count < 1:
            raise RetrainProtocolError("episode request_count must be positive")
        for name in ("new_traffic_mass", "true_oos_mass"):
            value = float(getattr(self, name))
            if not 0.0 <= value < 1.0:
                raise RetrainProtocolError(f"{name} must be in [0, 1)")
        if self.new_traffic_mass + self.true_oos_mass >= 1.0:
            raise RetrainProtocolError("new and true-OOS traffic leave no known traffic")
        if self.active_new_intents == 0 and self.new_traffic_mass != 0.0:
            raise RetrainProtocolError("stable-control episodes cannot contain novel traffic")
        if self.active_new_intents > 0 and self.new_traffic_mass <= 0.0:
            raise RetrainProtocolError("novel episodes need positive new traffic mass")


@dataclass(frozen=True)
class SimulatedEvent:
    sample_id: str
    result: ReviewResult
    resolved_label: str | None
    predicted_label: str
    suspicious: bool
    ood_score: float
    confidence: float


@dataclass(frozen=True)
class EpisodeResult:
    episode_id: str
    policy_sha256: str
    selection: dict[str, Any]
    hidden_spec: dict[str, Any]
    triggered: bool
    trigger_request: int | None
    first_novel_request: int | None
    trigger_delay_requests: int | None
    review_count: int
    alert_window_count: int
    false_alert_window_count: int
    retrain_count: int
    false_retrain_count: int
    unsupported_requests_before_adaptation: int
    final_ready_intents: int
    final_ready_samples: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_sensitivity_row(self) -> dict[str, Any]:
        """Flatten controller parameters for the freeze-report input contract."""
        value = self.to_dict()
        selection = dict(value.pop("selection"))
        return {**selection, **value}


def build_episode_grid(simulation: dict[str, Any]) -> list[EpisodeSpec]:
    specs: list[EpisodeSpec] = []
    base_seed = int(simulation.get("seed", 42))
    values = itertools.product(
        simulation["active_new_intents"],
        simulation["new_traffic_mass"],
        simulation["arrival"],
        simulation["class_frequency"],
    )
    for index, (active, mass, arrival, frequency) in enumerate(values):
        specs.append(
            EpisodeSpec(
                episode_id=f"episode-{index:04d}",
                active_new_intents=int(active),
                new_traffic_mass=float(mass),
                arrival=ArrivalPattern(arrival),
                frequency=FrequencyShape(frequency),
                request_count=int(simulation.get("request_count", 4_000)),
                true_oos_mass=float(simulation.get("true_oos_mass", 0.05)),
                seed=base_seed + index,
            )
        )
    control_seed_offset = len(specs)
    for index in range(int(simulation.get("stable_control_episodes", 3))):
        specs.append(
            EpisodeSpec(
                episode_id=f"stable-control-{index:02d}",
                active_new_intents=0,
                new_traffic_mass=0.0,
                arrival=ArrivalPattern.ABRUPT,
                frequency=FrequencyShape.UNIFORM,
                request_count=int(simulation.get("request_count", 4_000)),
                true_oos_mass=float(simulation.get("true_oos_mass", 0.05)),
                seed=base_seed + control_seed_offset + index,
            )
        )
    return specs


def sample_policy_selections(
    sensitivity: dict[str, list[Any]], *, limit: int, seed: int = 42
) -> list[dict[str, Any]]:
    """Deterministically sample the policy space without a Cartesian GPU-style grid."""
    if limit < 1:
        raise RetrainProtocolError("policy candidate limit must be positive")
    names = sorted(sensitivity)
    combinations = list(itertools.product(*(sensitivity[name] for name in names)))
    rng = random.Random(seed)
    if len(combinations) > limit:
        indices = sorted(rng.sample(range(len(combinations)), limit))
        combinations = [combinations[index] for index in indices]
    return [dict(zip(names, values, strict=True)) for values in combinations]


def simulate_episode(
    draft: dict[str, Any],
    selection: dict[str, Any],
    spec: EpisodeSpec,
    *,
    events: list[SimulatedEvent] | None = None,
) -> EpisodeResult:
    policy = _simulation_policy(draft, selection)
    controller = FrozenRetrainPolicy.from_policy(policy)
    episode_events = events if events is not None else generate_episode(spec)
    if len(episode_events) != spec.request_count:
        raise RetrainProtocolError("pre-generated episode length differs from its specification")
    window_size = int(selection["window_size"])
    selector = StratifiedReviewSelector(
        budget=int(selection["review_budget_per_window"]),
        audit_fraction=float(draft["review"]["audit_fraction"]),
        seed=spec.seed,
    )
    alert_oos = float(draft["monitoring"].get("simulation_oos_rate_threshold", 0.08))
    alert_low = float(draft["monitoring"].get("simulation_low_conf_rate_threshold", 0.08))
    consecutive = 0
    accumulated: dict[str, ReviewRecord] = {}
    first_seen_window: dict[str, int] = {}
    review_count = 0
    first_novel = next(
        (
            index
            for index, event in enumerate(episode_events, start=1)
            if event.result == ReviewResult.NEW_INTENT
        ),
        None,
    )
    unsupported_before = 0
    final_decision = None
    final_counts: dict[str, int] = {}
    trigger_request: int | None = None
    alert_windows = 0
    false_alert_windows = 0

    for window_index, start in enumerate(range(0, len(episode_events), window_size)):
        window = episode_events[start : start + window_size]
        if len(window) != window_size:
            break
        unsupported_before += sum(event.result == ReviewResult.NEW_INTENT for event in window)
        suspicious = sum(event.suspicious for event in window)
        low_conf = sum(event.confidence < 0.5 for event in window)
        oos_rate = suspicious / window_size
        low_conf_rate = low_conf / window_size
        anomalous = oos_rate > alert_oos or low_conf_rate > alert_low
        consecutive = consecutive + 1 if anomalous else 0
        if anomalous:
            alert_windows += 1
            if spec.active_new_intents == 0:
                false_alert_windows += 1
        window_reviews: tuple[ReviewRecord, ...] = ()
        if anomalous:
            candidates = [
                ReviewCandidate(
                    sample_id=event.sample_id,
                    model_version="champion-v0",
                    predicted_label=event.predicted_label,
                    ood_score=event.ood_score,
                    confidence=event.confidence,
                )
                for event in window
            ]
            selected = selector.select(candidates)
            event_by_id = {event.sample_id: event for event in window}
            resolved: list[ReviewRecord] = []
            for item in selected.selected:
                event = event_by_id[item.candidate.sample_id]
                record = ReviewRecord(
                    sample_id=event.sample_id,
                    stratum=item.stratum,
                    result=event.result,
                    source_model_version="champion-v0",
                    predicted_label=event.predicted_label,
                    resolved_label=event.resolved_label,
                    inclusion_probability=item.inclusion_probability,
                )
                resolved.append(record)
                if record.result == ReviewResult.NEW_INTENT:
                    accumulated.setdefault(record.sample_id, record)
                    first_seen_window.setdefault(str(record.resolved_label), window_index)
            window_reviews = tuple(resolved)
            review_count += len(resolved)

        novelty = tuple(sorted(accumulated.values(), key=lambda item: item.sample_id))
        ages = {
            label: window_index - first_window
            for label, first_window in sorted(first_seen_window.items())
        }
        evidence = RetrainEvidence(
            evidence_version="2.0",
            champion_version="champion-v0",
            dataset_version="simulated-data-v0",
            schema_version="simulated-schema-v0",
            window_id=f"{spec.episode_id}-window-{window_index:04d}",
            request_count=window_size,
            suspicious_request_count=suspicious,
            oos_rate=oos_rate,
            low_conf_rate=low_conf_rate,
            consecutive_alert_windows=consecutive,
            window_reviews=window_reviews,
            new_intent_reviews=novelty,
            new_intent_age_windows=ages,
            requests_since_last_retrain=start + window_size,
            windows_since_last_retrain=window_index + 1,
            training_policy_sha256="simulated-training-policy",
            monitoring_baseline_sha256="simulated-baseline",
        )
        final_decision = controller.decide(evidence, decided_at="simulation")
        final_counts = evidence.samples_per_new_intent
        if final_decision.action == RetrainAction.RETRAIN_REQUEST:
            trigger_request = start + window_size
            break

    ready = {
        label: count
        for label, count in final_counts.items()
        if count >= int(selection["min_train_samples_per_new_intent"])
    }
    false_retrain = int(
        trigger_request is not None
        and not any(event.result == ReviewResult.NEW_INTENT for event in episode_events)
    )
    return EpisodeResult(
        episode_id=spec.episode_id,
        policy_sha256=canonical_sha256(policy),
        selection=dict(selection),
        hidden_spec={
            **asdict(spec),
            "arrival": spec.arrival.value,
            "frequency": spec.frequency.value,
        },
        triggered=trigger_request is not None,
        trigger_request=trigger_request,
        first_novel_request=first_novel,
        trigger_delay_requests=(
            trigger_request - first_novel
            if trigger_request is not None and first_novel is not None
            else None
        ),
        review_count=review_count,
        alert_window_count=alert_windows,
        false_alert_window_count=false_alert_windows,
        retrain_count=int(trigger_request is not None),
        false_retrain_count=false_retrain,
        unsupported_requests_before_adaptation=unsupported_before,
        final_ready_intents=len(ready),
        final_ready_samples=sum(ready.values()),
    )


def generate_episode(spec: EpisodeSpec) -> list[SimulatedEvent]:
    rng = random.Random(spec.seed)
    labels = [f"novel_{index:02d}" for index in range(spec.active_new_intents)]
    label_weights = (
        [1.0] * len(labels)
        if spec.frequency == FrequencyShape.UNIFORM
        else [1.0 / (index + 1) for index in range(len(labels))]
    )
    events: list[SimulatedEvent] = []
    for index in range(spec.request_count):
        progress = index / max(1, spec.request_count - 1)
        novel_mass = _arrival_mass(spec, progress, index)
        draw = rng.random()
        if draw < novel_mass:
            result = ReviewResult.NEW_INTENT
            resolved = rng.choices(labels, weights=label_weights, k=1)[0]
            suspicious_probability = 0.90
        elif draw < novel_mass + spec.true_oos_mass:
            result = ReviewResult.TRUE_OOS
            resolved = None
            suspicious_probability = 0.92
        else:
            result = ReviewResult.EXISTING_INTENT
            resolved = f"known_{rng.randrange(90):02d}"
            suspicious_probability = 0.03
        suspicious = rng.random() < suspicious_probability
        confidence = rng.uniform(0.05, 0.45) if suspicious else rng.uniform(0.65, 0.99)
        ood_score = rng.uniform(0.70, 1.0) if suspicious else rng.uniform(0.0, 0.30)
        predicted = resolved if result == ReviewResult.EXISTING_INTENT else "oos"
        events.append(
            SimulatedEvent(
                sample_id=f"{spec.episode_id}-{index:06d}",
                result=result,
                resolved_label=resolved,
                predicted_label=str(predicted),
                suspicious=suspicious,
                ood_score=ood_score,
                confidence=confidence,
            )
        )
    return events


def pareto_front(results: Iterable[EpisodeResult]) -> list[dict[str, Any]]:
    """Aggregate policies and keep non-dominated cost/delay candidates."""
    grouped: dict[str, list[EpisodeResult]] = {}
    for result in results:
        grouped.setdefault(result.policy_sha256, []).append(result)
    rows: list[dict[str, Any]] = []
    for policy_hash, values in grouped.items():
        delays = [
            (
                value.trigger_delay_requests
                if value.trigger_delay_requests is not None
                else int(value.hidden_spec["request_count"]) + 1
            )
            for value in values
        ]
        rows.append(
            {
                "policy_sha256": policy_hash,
                "selection": values[0].selection,
                "episode_count": len(values),
                "trigger_coverage": sum(value.triggered for value in values) / len(values),
                "mean_trigger_delay_requests": sum(delays) / len(delays),
                "mean_review_count": sum(value.review_count for value in values) / len(values),
                "false_alert_window_count": sum(
                    value.false_alert_window_count for value in values
                ),
                "mean_unsupported_requests": sum(
                    value.unsupported_requests_before_adaptation for value in values
                )
                / len(values),
                "false_retrain_count": sum(value.false_retrain_count for value in values),
            }
        )
    objective_names = (
        "mean_trigger_delay_requests",
        "mean_review_count",
        "mean_unsupported_requests",
        "false_alert_window_count",
        "false_retrain_count",
    )
    front = []
    for candidate in rows:
        dominated = any(
            all(other[name] <= candidate[name] for name in objective_names)
            and any(other[name] < candidate[name] for name in objective_names)
            for other in rows
            if other is not candidate
        )
        if not dominated:
            front.append(candidate)
    return sorted(
        front,
        key=lambda row: (
            row["false_retrain_count"],
            row["mean_unsupported_requests"],
            row["mean_review_count"],
        ),
    )


def _arrival_mass(spec: EpisodeSpec, progress: float, index: int) -> float:
    if spec.arrival == ArrivalPattern.ABRUPT:
        return 0.0 if progress < 0.20 else spec.new_traffic_mass
    if spec.arrival == ArrivalPattern.GRADUAL:
        return spec.new_traffic_mass * progress
    period = max(20, spec.request_count // 10)
    active = (index // period) % 2 == 1
    return min(0.90 - spec.true_oos_mass, spec.new_traffic_mass * 2.0) if active else 0.0


def _simulation_policy(draft: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    missing = sorted(set(draft["sensitivity"]) - set(selection))
    if missing:
        raise RetrainProtocolError("simulation selection is missing: " + ", ".join(missing))
    return {
        "policy_schema_version": "2.0",
        "policy_id": str(draft["policy_id"]),
        "status": "frozen",
        "scope": "task_free_stream",
        "frozen_at": "simulation",
        "source_sensitivity_sha256": "simulation",
        "selected": dict(selection),
        "monitoring": dict(draft["monitoring"]),
        "review": dict(draft["review"]),
        "traffic_estimation": dict(draft["traffic_estimation"]),
        "performance": dict(draft["performance"]),
        "recalibration_trigger": dict(draft["recalibration_trigger"]),
        "calibration_gate": dict(draft["calibration_gate"]),
        "data_gate": dict(draft["data_gate"]),
    }
