from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

from intent_mlops.domain import PredictionEvent
from intent_mlops.retraining.evidence import RetrainProtocolError, ReviewStratum


@dataclass(frozen=True)
class ReviewCandidate:
    sample_id: str
    model_version: str
    predicted_label: str
    ood_score: float
    confidence: float

    @classmethod
    def from_prediction(cls, event: PredictionEvent) -> ReviewCandidate:
        return cls(
            sample_id=event.event_id,
            model_version=event.prediction.model_version,
            predicted_label=event.prediction.predicted_intent,
            ood_score=event.ood_score,
            confidence=event.prediction.confidence,
        )


@dataclass(frozen=True)
class SelectedReview:
    candidate: ReviewCandidate
    stratum: ReviewStratum
    inclusion_probability: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": asdict(self.candidate),
            "stratum": self.stratum,
            "inclusion_probability": self.inclusion_probability,
        }


@dataclass(frozen=True)
class ReviewSelection:
    selected: tuple[SelectedReview, ...]
    population_size: int
    requested_budget: int
    discovery_count: int
    audit_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "population_size": self.population_size,
            "requested_budget": self.requested_budget,
            "discovery_count": self.discovery_count,
            "audit_count": self.audit_count,
            "selected": [item.to_dict() for item in self.selected],
        }


class StratifiedReviewSelector:
    """Budgeted novelty discovery plus an unbiased random audit stratum."""

    def __init__(self, budget: int, audit_fraction: float = 0.25, seed: int = 42):
        if budget < 2:
            raise RetrainProtocolError("review budget must be at least two")
        if not 0.0 < audit_fraction < 1.0:
            raise RetrainProtocolError("audit_fraction must be between zero and one")
        self.budget = budget
        self.audit_fraction = audit_fraction
        self.seed = seed

    def select(self, candidates: list[ReviewCandidate]) -> ReviewSelection:
        unique = {candidate.sample_id: candidate for candidate in candidates}
        if len(unique) != len(candidates):
            raise RetrainProtocolError("review candidate buffer has duplicate sample IDs")
        population = sorted(unique.values(), key=lambda item: item.sample_id)
        if not population:
            return ReviewSelection((), 0, self.budget, 0, 0)

        selected_budget = min(self.budget, len(population))
        audit_count = min(
            max(1, round(selected_budget * self.audit_fraction)),
            selected_budget - 1 if selected_budget > 1 else 1,
        )
        discovery_count = selected_budget - audit_count
        rng = random.Random(self.seed)
        audit = rng.sample(population, audit_count)
        audit_ids = {candidate.sample_id for candidate in audit}
        audit_probability = audit_count / len(population)

        discovery_pool = [
            candidate for candidate in population if candidate.sample_id not in audit_ids
        ]
        discovery_pool.sort(key=lambda item: (-item.ood_score, item.confidence, item.sample_id))
        discovery = discovery_pool[:discovery_count]
        selected = [
            SelectedReview(candidate, ReviewStratum.DISCOVERY, None) for candidate in discovery
        ]
        selected.extend(
            SelectedReview(
                candidate,
                ReviewStratum.RANDOM_AUDIT,
                audit_probability,
            )
            for candidate in sorted(audit, key=lambda item: item.sample_id)
        )
        return ReviewSelection(
            selected=tuple(selected),
            population_size=len(population),
            requested_budget=self.budget,
            discovery_count=len(discovery),
            audit_count=len(audit),
        )
