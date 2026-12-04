from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import PredictionEvent
from intent_mlops.idempotency import validate_idempotency_key
from intent_mlops.inference.gateway import ModelGateway
from intent_mlops.monitoring.ood import OODDetector
from intent_mlops.ops.telemetry import observe_inference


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

    def cached_prediction(self, text: str, *, idempotency_key: str):
        validate_idempotency_key(idempotency_key)
        return self.repository.completed_prediction_request(idempotency_key, hashlib.sha256(text.encode("utf-8")).hexdigest())

    def predict(self, text: str, *, idempotency_key: str | None = None) -> PredictionEvent:
        if not text or not text.strip():
            raise ValueError("text must not be empty")

        owner = None
        if idempotency_key is not None:
            validate_idempotency_key(idempotency_key)
            fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
            owner, cached = self.repository.claim_prediction_request(idempotency_key, fingerprint)
            if cached is not None:
                return cached
        try:
            return self._predict_and_save(text, idempotency_key, owner)
        except Exception:
            if idempotency_key is not None and owner is not None:
                try:
                    self.repository.release_prediction_request(idempotency_key, owner)
                except Exception:
                    logging.getLogger(__name__).exception("Unable to release failed prediction request")
            raise

    def _predict_and_save(
        self, text: str, request_key: str | None, request_owner: str | None,
    ) -> PredictionEvent:
        timestamp = datetime.now(UTC).isoformat()
        start, outcome = perf_counter(), "ERROR"
        try:
            prediction = self.gateway.predict(text.strip())
            outcome = "SUCCESS"
        finally:
            observe_inference(self.repository, outcome, (perf_counter() - start) * 1000)
        ood_score = self.ood_detector.score(text, prediction)
        threshold = float(getattr(self.gateway, "ood_threshold", self.ood_threshold))
        event = PredictionEvent(
            event_id=str(uuid4()),
            timestamp=timestamp,
            text=text.strip(),
            prediction=prediction,
            ood_score=ood_score,
            is_ood=ood_score >= threshold,
        )
        self.repository.save_prediction(
            event, review_reason="OOD" if event.is_ood else None,
            request_key=request_key, request_owner=request_owner,
        )
        return event
