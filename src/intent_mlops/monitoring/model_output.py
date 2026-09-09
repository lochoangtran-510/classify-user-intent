from __future__ import annotations

from intent_mlops.domain import PredictionResult
from intent_mlops.monitoring.ood import OODDetector


class ModelOutputOODDetector(OODDetector):
    """Uses the prompt-only model's explicit OOS probability without inspecting truth labels."""

    def score(self, text: str, prediction: PredictionResult) -> float:
        del text
        if prediction.predicted_intent == "oos":
            return prediction.confidence
        return float(prediction.probabilities.get("oos", max(0.0, 1.0 - prediction.confidence)))
