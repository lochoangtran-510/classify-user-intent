"""Optional offline replay replacement from released discovery corrections.

This module is intentionally not wired into serving or historical snapshot policy.
"""

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def normalized(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def replace_one_reviewed_example(
    replay: list[dict],
    correction: dict,
    *,
    cutoff: int,
    old_intents: set[str],
    excluded_texts: set[str],
) -> tuple[list[dict], dict]:
    """Replace the most redundant same-label replay row; preserve every budget.

    Redundancy is maximum lexical cosine to another same-label replay row. Ties
    resolve by sample ID. No audit score or evaluation label selects the slot.
    """
    if correction.get("stratum") != "DISCOVERY" or correction.get("result") != "EXISTING_INTENT":
        raise ValueError("Only confirmed discovery reviews of existing intents are eligible")
    label = correction["resolved_label"]
    if label not in old_intents or label == "oos":
        raise ValueError("Correction label must already be supported by the parent")
    if correction["released_at_sequence"] > cutoff:
        raise ValueError("Review has not been released at the declared cutoff")
    if correction["predicted_label"] == label:
        raise ValueError("This trial only consumes actual label corrections")
    text = normalized(correction["text"])
    if text in {normalized(s) for s in excluded_texts}:
        raise ValueError("Correction overlaps an evaluation or audit text")
    if any(
        normalized(r["text"]) == text or r["sample_id"] == correction["sample_id"] for r in replay
    ):
        raise ValueError("Correction is already represented in replay")
    indices = [i for i, r in enumerate(replay) if r["label"] == label]
    if len(indices) < 2:
        raise ValueError("Need at least two same-label replay rows to choose a redundant slot")
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
        [replay[i]["text"] for i in indices]
    )
    similarities = (vectors @ vectors.T).toarray()
    np.fill_diagonal(similarities, -np.inf)
    redundancy = similarities.max(axis=1)
    chosen = min(
        range(len(indices)), key=lambda j: (-redundancy[j], replay[indices[j]]["sample_id"])
    )
    slot = indices[chosen]
    replacement = {
        "sample_id": correction["sample_id"],
        "text": correction["text"],
        "label": label,
        "source_sample_id": correction["source_sample_id"],
        "confirmed_by_review": True,
        "review_stratum": correction["stratum"],
        "review_inclusion_probability": None,
        "source_model_version": correction["source_model_version"],
        "review_released_at_sequence": correction["released_at_sequence"],
    }
    treatment = deepcopy(replay)
    removed = treatment[slot]
    treatment[slot] = replacement
    if Counter(r["label"] for r in replay) != Counter(r["label"] for r in treatment):
        raise ValueError("Replay class budget changed")
    if len({r["sample_id"] for r in treatment}) != len(treatment):
        raise ValueError("Replay IDs are no longer unique")
    return treatment, {
        "slot": slot,
        "removed": removed,
        "inserted": replacement,
        "selection": "max_same_label_lexical_redundancy_then_sample_id",
        "removed_row_max_similarity": float(redundancy[chosen]),
    }
