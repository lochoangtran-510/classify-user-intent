import numpy as np
import pytest
from scipy.stats import beta

from intent_mlops.retraining.pseudo_unknown import budget_threshold
from intent_mlops.retraining.tolerance_calibration import tolerance_threshold


def test_rank_has_required_beta_coverage_and_is_minimal():
    values = np.arange(1020, dtype=float)
    threshold, rank = tolerance_threshold(values)
    assert beta.cdf(.97, rank, len(values) + 1 - rank) <= .05
    assert beta.cdf(.97, rank - 1, len(values) + 2 - rank) > .05
    assert threshold > budget_threshold(values)
    assert int((values >= threshold).sum()) == len(values) - rank


def test_ties_and_insufficient_or_invalid_data():
    assert tolerance_threshold(np.ones(1000))[0] > 1
    for values in [[], [np.nan], np.ones(50), [[1, 2]]]:
        with pytest.raises(ValueError):
            tolerance_threshold(values)
