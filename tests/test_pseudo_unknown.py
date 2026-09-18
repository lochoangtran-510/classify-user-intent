import numpy as np
import pytest

from intent_mlops.retraining.pseudo_unknown import budget_threshold, intent_folds, masked_distance


def test_holdout_excludes_nearest_hidden_prototype():
    matrix = np.array([[0.01, 0.5, 0.4], [0.6, 0.2, 0.1]])
    assert masked_distance(matrix, ["a", "b", "c"], ["a"]).tolist() == [0.4, 0.1]
    with pytest.raises(ValueError):
        masked_distance(matrix, ["a", "b", "c"], ["a", "b", "c"])


def test_fold_partition_and_tie_safe_budget():
    old, new = [f"old{i}" for i in range(90)], [f"new{i}" for i in range(12)]
    folds = intent_folds(old, new)
    assert folds == intent_folds(old[::-1], new[::-1])
    assert sorted(x for fold in folds for x in fold) == sorted(old + new)
    assert len({x for f in folds for x in f}) == 102
    scores = np.arange(1000) / 1000
    t = budget_threshold(scores)
    assert int((scores >= t).sum()) == 29
    assert budget_threshold(np.ones(100)) > 1
    with pytest.raises(ValueError):
        budget_threshold([0.1, 0.2])
