from __future__ import annotations

from dataclasses import asdict, dataclass

from intent_mlops.retraining.policy import RetrainAction, RetrainDecision


@dataclass(frozen=True)
class RetrainJobResult:
    decision_id: str
    promoted: bool
    gpu_minutes: float
    hidden_novelty_present: bool | None = None


@dataclass(frozen=True)
class RetrainPolicyMetrics:
    decision_count: int
    alert_count: int
    review_request_count: int
    retrain_count: int
    promoted_count: int
    wasted_retrain_count: int
    useful_retrain_rate: float | None
    wasted_retrain_rate: float | None
    false_retrain_rate: float | None
    gpu_minutes: float

    def to_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


def summarize_retrain_policy(
    decisions: list[RetrainDecision], job_results: list[RetrainJobResult]
) -> RetrainPolicyMetrics:
    decision_ids = [decision.decision_id for decision in decisions]
    if len(decision_ids) != len(set(decision_ids)):
        raise ValueError("retrain decisions must be unique")
    result_ids = [result.decision_id for result in job_results]
    if len(result_ids) != len(set(result_ids)):
        raise ValueError("retrain job results must be unique")
    retrain_ids = {
        decision.decision_id
        for decision in decisions
        if decision.action == RetrainAction.RETRAIN_REQUEST
    }
    if not set(result_ids) <= retrain_ids:
        raise ValueError("job result does not belong to a RETRAIN_REQUEST")
    promoted = sum(result.promoted for result in job_results)
    retrains = len(job_results)
    wasted = retrains - promoted
    truth_available = [
        result for result in job_results if result.hidden_novelty_present is not None
    ]
    false_retrains = sum(result.hidden_novelty_present is False for result in truth_available)
    return RetrainPolicyMetrics(
        decision_count=len(decisions),
        alert_count=sum(
            decision.conditions.get("sustained_monitoring_alert", False) for decision in decisions
        ),
        review_request_count=sum(
            decision.action == RetrainAction.REVIEW_REQUIRED for decision in decisions
        ),
        retrain_count=retrains,
        promoted_count=promoted,
        wasted_retrain_count=wasted,
        useful_retrain_rate=promoted / retrains if retrains else None,
        wasted_retrain_rate=wasted / retrains if retrains else None,
        false_retrain_rate=(false_retrains / len(truth_available) if truth_available else None),
        gpu_minutes=sum(float(result.gpu_minutes) for result in job_results),
    )
