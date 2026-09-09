from __future__ import annotations

from abc import ABC, abstractmethod

from intent_mlops.domain import PredictionResult


class OODDetector(ABC):
    @abstractmethod
    def score(self, text: str, prediction: PredictionResult) -> float:
        raise NotImplementedError


class KeywordOODDetector(OODDetector):
    """Predictable stand-in for the future frozen-encoder prototype detector."""

    def __init__(self, ood_tokens: tuple[str, ...] = ("crypto", "bitcoin", "usdt", "wallet")):
        self.ood_tokens = tuple(token.casefold() for token in ood_tokens)

    def score(self, text: str, prediction: PredictionResult) -> float:
        normalized = text.casefold()
        if any(token in normalized for token in self.ood_tokens):
            return 0.93
        if prediction.confidence < 0.60:
            return 0.76
        return round(max(0.05, 1.0 - prediction.confidence), 6)
