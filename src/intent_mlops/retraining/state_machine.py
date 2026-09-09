from __future__ import annotations

from enum import StrEnum


class RetrainWorkflowState(StrEnum):
    STABLE = "STABLE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    ACCUMULATING = "ACCUMULATING"
    CALIBRATION_REQUESTED = "CALIBRATION_REQUESTED"
    RECALIBRATING = "RECALIBRATING"
    RETRAIN_REQUESTED = "RETRAIN_REQUESTED"
    TRAINING = "TRAINING"
    CANDIDATE_READY = "CANDIDATE_READY"
    PROMOTION_GATE = "PROMOTION_GATE"


ALLOWED_RETRAIN_TRANSITIONS: dict[RetrainWorkflowState, set[RetrainWorkflowState]] = {
    RetrainWorkflowState.STABLE: {
        RetrainWorkflowState.REVIEW_REQUIRED,
        RetrainWorkflowState.RETRAIN_REQUESTED,
    },
    RetrainWorkflowState.REVIEW_REQUIRED: {
        RetrainWorkflowState.ACCUMULATING,
        RetrainWorkflowState.STABLE,
    },
    RetrainWorkflowState.ACCUMULATING: {
        RetrainWorkflowState.ACCUMULATING,
        RetrainWorkflowState.CALIBRATION_REQUESTED,
        RetrainWorkflowState.RETRAIN_REQUESTED,
        RetrainWorkflowState.STABLE,
    },
    RetrainWorkflowState.CALIBRATION_REQUESTED: {RetrainWorkflowState.RECALIBRATING},
    RetrainWorkflowState.RECALIBRATING: {
        RetrainWorkflowState.ACCUMULATING,
        RetrainWorkflowState.STABLE,
    },
    RetrainWorkflowState.RETRAIN_REQUESTED: {RetrainWorkflowState.TRAINING},
    RetrainWorkflowState.TRAINING: {
        RetrainWorkflowState.CANDIDATE_READY,
        RetrainWorkflowState.ACCUMULATING,
    },
    RetrainWorkflowState.CANDIDATE_READY: {RetrainWorkflowState.PROMOTION_GATE},
    RetrainWorkflowState.PROMOTION_GATE: {
        RetrainWorkflowState.STABLE,
        RetrainWorkflowState.ACCUMULATING,
    },
}


class RetrainStateMachine:
    def __init__(self, initial: RetrainWorkflowState = RetrainWorkflowState.STABLE):
        self.state = initial

    def transition(self, target: RetrainWorkflowState) -> RetrainWorkflowState:
        if target not in ALLOWED_RETRAIN_TRANSITIONS[self.state]:
            raise ValueError(f"invalid retrain transition: {self.state} -> {target}")
        self.state = target
        return self.state
