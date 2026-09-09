from __future__ import annotations

from intent_mlops.domain import LifecycleState

ALLOWED_TRANSITIONS: dict[LifecycleState, set[LifecycleState]] = {
    LifecycleState.STABLE: {LifecycleState.DRIFT_ALERT, LifecycleState.RETRAIN_QUEUED},
    LifecycleState.DRIFT_ALERT: {LifecycleState.LABELING, LifecycleState.STABLE},
    LifecycleState.LABELING: {LifecycleState.NEW_INTENT_CONFIRMED, LifecycleState.STABLE},
    LifecycleState.NEW_INTENT_CONFIRMED: {LifecycleState.RETRAIN_QUEUED},
    LifecycleState.RETRAIN_QUEUED: {LifecycleState.TRAINING, LifecycleState.FAILED},
    LifecycleState.TRAINING: {LifecycleState.EVALUATING, LifecycleState.FAILED},
    LifecycleState.EVALUATING: {
        LifecycleState.DEPLOYED,
        LifecycleState.REJECTED,
        LifecycleState.FAILED,
    },
    LifecycleState.DEPLOYED: {LifecycleState.STABLE, LifecycleState.ROLLBACK},
    LifecycleState.ROLLBACK: {LifecycleState.STABLE},
    LifecycleState.REJECTED: {LifecycleState.STABLE},
    LifecycleState.FAILED: {LifecycleState.STABLE, LifecycleState.RETRAIN_QUEUED},
}


class LifecycleStateMachine:
    def __init__(self, initial: LifecycleState = LifecycleState.STABLE):
        self.state = initial

    def transition(self, target: LifecycleState) -> LifecycleState:
        allowed = ALLOWED_TRANSITIONS[self.state]
        if target not in allowed:
            raise ValueError(f"invalid lifecycle transition: {self.state} -> {target}")
        self.state = target
        return self.state
