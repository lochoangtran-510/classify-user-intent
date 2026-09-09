from __future__ import annotations

from intent_mlops.domain import ModelMetrics, QualityGateDecision


class QualityGate:
    """Legacy scalar gate retained for the no-GPU mock lifecycle demo."""

    def __init__(
        self,
        max_old_f1_drop: float,
        min_new_f1: float,
        max_overall_f1_drop: float,
    ):
        self.max_old_f1_drop = max_old_f1_drop
        self.min_new_f1 = min_new_f1
        self.max_overall_f1_drop = max_overall_f1_drop

    def evaluate(
        self,
        candidate: ModelMetrics,
        champion: ModelMetrics | None = None,
    ) -> QualityGateDecision:
        reasons: list[str] = []

        if candidate.new_intent_f1 < self.min_new_f1:
            reasons.append(
                f"new_intent_f1={candidate.new_intent_f1:.4f} is below {self.min_new_f1:.4f}"
            )

        if champion is not None:
            old_drop = champion.old_intent_f1 - candidate.old_intent_f1
            if old_drop > self.max_old_f1_drop:
                reasons.append(
                    f"old_intent_f1 drop={old_drop:.4f} exceeds {self.max_old_f1_drop:.4f}"
                )

            overall_drop = champion.macro_f1 - candidate.macro_f1
            if overall_drop > self.max_overall_f1_drop:
                reasons.append(
                    f"macro_f1 drop={overall_drop:.4f} exceeds {self.max_overall_f1_drop:.4f}"
                )

        return QualityGateDecision(accepted=not reasons, reasons=tuple(reasons))
