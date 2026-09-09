from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import PredictionEvent
from intent_mlops.inference.gateway import ModelGateway
from intent_mlops.monitoring.ood import OODDetector


class PredictionService:
    def __init__(
        self,
        gateway: ModelGateway,
        ood_detector: OODDetector,
        repository: SQLiteRepository,
        ood_threshold: float,
    ):
        self.gateway = gateway
        self.ood_detector = ood_detector
        self.repository = repository
        self.ood_threshold = ood_threshold

    def predict(self, text: str) -> PredictionEvent:
        if not text or not text.strip():
            raise ValueError("text must not be empty")

        timestamp = datetime.now(UTC).isoformat()
        prediction = self.gateway.predict(text.strip())
        ood_score = self.ood_detector.score(text, prediction)
        event = PredictionEvent(
            event_id=str(uuid4()),
            timestamp=timestamp,
            text=text.strip(),
            prediction=prediction,
            ood_score=ood_score,
            is_ood=ood_score >= self.ood_threshold,
        )
        self.repository.save_prediction(event)

        if event.is_ood:
            self.repository.enqueue_review(
                review_id=str(uuid4()),
                event_id=event.event_id,
                reason="OOD",
                created_at=timestamp,
            )
        return event
