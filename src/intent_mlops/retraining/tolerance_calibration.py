"""Experimental order-statistic threshold; never wired into serving policy."""
import numpy as np
from scipy.stats import binom


def tolerance_threshold(scores, alpha=0.03, confidence=0.95):
    """Upper tolerance limit under IID sampling; no IID claim for reused validation."""
    values = np.sort(np.asarray(scores, dtype=float))
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Require a nonempty finite vector')
    if not 0 < alpha < 1 or not 0 < confidence < 1:
        raise ValueError('Invalid alpha or confidence')
    ranks = np.arange(1, len(values) + 1)
    feasible = ranks[binom.cdf(ranks - 1, len(values), 1 - alpha) >= confidence]
    if not len(feasible):
        raise ValueError('Insufficient calibration data for tolerance limit')
    rank = int(feasible[0])
    return float(np.nextafter(values[rank - 1], np.inf)), rank
