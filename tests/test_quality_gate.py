from __future__ import annotations

import unittest

from intent_mlops.domain import ModelMetrics
from intent_mlops.evaluation.quality_gate import QualityGate


def metrics(macro: float, old: float, new: float) -> ModelMetrics:
    return ModelMetrics(
        macro_f1=macro,
        old_intent_f1=old,
        new_intent_f1=new,
        harmonic_f1=0.85,
        ood_auroc=0.90,
        ood_fpr95=0.10,
        forgetting=0.02,
        training_time_sec=100,
    )


class QualityGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = QualityGate(
            max_old_f1_drop=0.02,
            min_new_f1=0.80,
            max_overall_f1_drop=0.01,
        )

    def test_accepts_balanced_candidate(self) -> None:
        decision = self.gate.evaluate(metrics(0.91, 0.92, 0.86), metrics(0.90, 0.93, 0.80))
        self.assertTrue(decision.accepted)

    def test_rejects_forgetting_candidate(self) -> None:
        decision = self.gate.evaluate(metrics(0.87, 0.88, 0.90), metrics(0.90, 0.93, 0.80))
        self.assertFalse(decision.accepted)
        self.assertGreaterEqual(len(decision.reasons), 1)


if __name__ == "__main__":
    unittest.main()
