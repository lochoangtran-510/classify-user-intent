from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.inference.gateway import MockModelGateway
from intent_mlops.inference.service import PredictionService
from intent_mlops.monitoring.ood import KeywordOODDetector
from intent_mlops.monitoring.window import TriggerEngine, WindowMonitor
from intent_mlops.retraining.review_selection import (
    ReviewCandidate,
    StratifiedReviewSelector,
)


class PredictionAndMonitoringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.repository = SQLiteRepository(Path(self.temporary.name) / "app.db")
        self.repository.initialize()
        self.service = PredictionService(
            gateway=MockModelGateway(),
            ood_detector=KeywordOODDetector(),
            repository=self.repository,
            ood_threshold=0.70,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_prediction_is_logged_and_ood_is_queued(self) -> None:
        known = self.service.predict("Please cancel my transfer")
        unknown = self.service.predict("I want to connect my crypto wallet")

        self.assertFalse(known.is_ood)
        self.assertTrue(unknown.is_ood)
        self.assertEqual(self.repository.counts()["prediction_events"], 2)
        self.assertEqual(self.repository.counts()["review_queue"], 1)

    def test_window_triggers_on_high_ood_rate(self) -> None:
        for text in (
            "Please cancel my transfer",
            "Show my account balance",
            "Connect a crypto wallet",
            "Pay with bitcoin",
        ):
            self.service.predict(text)

        metrics = WindowMonitor().evaluate(self.repository.list_prediction_events())
        reasons = TriggerEngine(minimum_samples=4, ood_rate_threshold=0.25).reasons(metrics)

        self.assertAlmostEqual(metrics.ood_rate, 0.5)
        self.assertIn("HIGH_OOD_RATE", reasons)

    def test_stratified_review_metadata_is_persisted_for_evidence(self) -> None:
        self.service.predict("Please cancel my transfer")
        self.service.predict("Connect a crypto wallet")
        events = self.repository.list_prediction_events()
        selection = StratifiedReviewSelector(2, audit_fraction=0.5, seed=3).select(
            [ReviewCandidate.from_prediction(event) for event in events]
        )
        self.repository.enqueue_review_selection(
            selection, reason="SUSTAINED_MONITORING_ANOMALY", created_at="2026-09-05"
        )
        for item in selection.selected:
            self.repository.complete_review(
                item.candidate.sample_id,
                item.candidate.predicted_label,
                "2026-09-05",
                review_result="EXISTING_INTENT",
            )
        records = self.repository.list_structured_review_records()
        self.assertEqual(len(records), 2)
        audit = [row for row in records if row["stratum"] == "RANDOM_AUDIT"]
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["inclusion_probability"], 0.5)


if __name__ == "__main__":
    unittest.main()
