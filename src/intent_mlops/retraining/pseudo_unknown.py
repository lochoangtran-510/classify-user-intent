"""Deterministic detector-only holdouts and known-score budget calibration."""

import hashlib
import math

import numpy as np


def stable_order(values, salt):
    return sorted(values, key=lambda value: hashlib.sha256(f"{salt}:{value}".encode()).hexdigest())


def intent_folds(old, new, count=5):
    folds = [[] for _ in range(count)]
    for group, labels in (("old", old), ("new", new)):
        for index, label in enumerate(stable_order(labels, f"42:{group}")):
            folds[index % count].append(label)
    return [sorted(fold) for fold in folds]


def calibration_ids(frame):
    result = []
    for label, rows in frame.groupby("original_label", sort=True):
        ids = stable_order(rows.source_sample_id.tolist(), f"42:rows:{label}")
        result.extend(ids[: len(ids) // 2])
    return set(result)


def budget_threshold(scores, alpha=0.03):
    """Conservative finite-sample rank, with strict rejection above the order statistic.

    This experiment does not claim coverage guarantees: adapter selection already
    accessed validation, and examples are stratified benchmark samples.
    """
    scores = np.sort(np.asarray(scores, dtype=float))
    if len(scores) == 0 or not np.isfinite(scores).all() or not 0 < alpha < 1:
        raise ValueError("Require finite known calibration scores and 0 < alpha < 1")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        raise ValueError("Insufficient calibration samples for this false-positive budget")
    return float(np.nextafter(scores[rank - 1], np.inf))


def masked_distance(distances, labels, hidden):
    keep = [i for i, label in enumerate(labels) if label not in set(hidden)]
    if not keep:
        raise ValueError("Cannot hide every prototype")
    return np.asarray(distances)[:, keep].min(axis=1)
