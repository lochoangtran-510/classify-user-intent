import builtins
import importlib.util
import math
from pathlib import Path

import pytest
import torch

from intent_mlops.retraining.contrastive_objective import (
    detector_last_prompt,
    masked_completion_ce,
    paired_epoch_order,
    supervised_contrastive_loss,
)


def test_helper_import_does_not_require_torch(monkeypatch):
    original = builtins.__import__

    def forbid_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("Preparing a payload must not import Torch")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_torch)
    path = Path(__file__).parents[1] / "src/intent_mlops/retraining/contrastive_objective.py"
    spec = importlib.util.spec_from_file_location("standalone_contrastive", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.paired_epoch_order(["a", "a"], 42, 0) in ([0, 1], [1, 0])


def test_paired_sampler_preserves_exact_row_exposure_and_complete_pairs():
    labels = ["a"] * 5 + ["b"] * 6 + ["c"] * 3 + ["oos"] * 3 + ["d"]
    paired_rows = sum(labels.count(label) // 2 * 2 for label in set(labels))
    orders = [paired_epoch_order(labels, 42, epoch) for epoch in range(3)]
    assert orders[0] == paired_epoch_order(labels, 42, 0)
    assert len({tuple(order) for order in orders}) == 3
    for order in orders:
        assert sorted(order) == list(range(len(labels)))
        for start in range(0, paired_rows, 2):
            assert labels[order[start]] == labels[order[start + 1]]
            assert start // 4 == (start + 1) // 4
    assert paired_epoch_order([], 42, 0) == []
    with pytest.raises(ValueError, match="epoch"):
        paired_epoch_order(labels, 42, -1)


def test_masked_ce_matches_causal_shift_and_token_average_with_autograd():
    logits = torch.tensor(
        [
            [[2.0, 0, -1], [0, 3, 1], [1, 2, 0], [0, 0, 1]],
            [[2.0, 1, 0], [0, 1, 2], [2, 0, 1], [0, 1, 0]],
        ],
        requires_grad=True,
    )
    labels = torch.tensor([[-100, -100, 2, 1], [-100, 1, -100, -100]])
    log_probabilities = logits.log_softmax(dim=-1)
    expected = -(
        log_probabilities[0, 1, 2]
        + log_probabilities[0, 2, 1]
        + log_probabilities[1, 0, 1]
    ) / 3
    actual = masked_completion_ce(logits, labels)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.count_nonzero(logits.grad[0, 0]) == 0
    assert torch.count_nonzero(logits.grad[0, 1]) > 0
    assert torch.count_nonzero(logits.grad[0, 3]) == 0
    assert torch.count_nonzero(logits.grad[1, 1:]) == 0


def test_masked_ce_all_masked_returns_a_differentiable_zero():
    logits = torch.randn(2, 4, 3, requires_grad=True)
    loss = masked_completion_ce(logits, torch.full((2, 4), -100))
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(logits.grad) == 0
    with pytest.raises(ValueError, match="logits"):
        masked_completion_ce(logits, torch.full((2, 3), -100))


def test_detector_selects_last_prompt_token_under_both_padding_sides_without_detaching():
    # The attended inputs are prompt-only. Padding sentinels must never be pooled.
    hidden = torch.tensor(
        [
            [[9.0, 9], [9, 9], [1, 0], [0, 1], [3, 4]],
            [[1.0, 0], [0, 1], [3, 4], [9, 9], [9, 9]],
        ],
        requires_grad=True,
    )
    attention = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 0, 0]])
    embedding = detector_last_prompt(hidden, attention)
    torch.testing.assert_close(embedding, torch.tensor([[0.6, 0.8], [0.6, 0.8]]))
    embedding[:, 0].sum().backward()
    assert torch.count_nonzero(hidden.grad[0, :4]) == 0
    assert torch.count_nonzero(hidden.grad[0, 4]) > 0
    assert torch.count_nonzero(hidden.grad[1, :2]) == 0
    assert torch.count_nonzero(hidden.grad[1, 2]) > 0
    assert torch.count_nonzero(hidden.grad[1, 3:]) == 0
    with pytest.raises(ValueError, match="attended"):
        detector_last_prompt(hidden, torch.zeros_like(attention))


def independent_supcon(angles, labels, temperature):
    losses = []
    for anchor, label in enumerate(labels):
        others = [i for i in range(len(labels)) if i != anchor]
        positives = [i for i in others if labels[i] == label]
        if not positives:
            continue
        logits = {i: math.cos(angles[anchor] - angles[i]) / temperature for i in others}
        maximum = max(logits.values())
        normalizer = maximum + math.log(sum(math.exp(x - maximum) for x in logits.values()))
        losses.append(-sum(logits[i] - normalizer for i in positives) / len(positives))
    return sum(losses) / len(losses)


def test_supcon_matches_hand_calculation_and_excludes_anchor_self():
    angles = [0, 0.1, 0.25, 0.4, 1.5, 1.6]
    views = torch.tensor([[math.cos(a), math.sin(a)] for a in angles]).reshape(3, 2, 2)
    views.requires_grad_()
    class_ids = torch.tensor([0, 0, 1])
    actual, stats = supervised_contrastive_loss(
        views, class_ids, temperature=0.2, row_ids=["a", "b", "c"]
    )
    expected = independent_supcon(angles, [0, 0, 0, 0, 1, 1], 0.2)
    assert actual.item() == pytest.approx(expected, abs=1e-6)
    assert stats["known_anchors"] == 6
    assert stats["anchors_with_positive"] == 6
    assert stats["anchors_with_distinct_row_positive"] == 4
    actual.backward()
    assert torch.isfinite(views.grad).all()
    assert torch.count_nonzero(views.grad) > 0


def test_oos_is_excluded_from_anchors_negatives_and_gradients():
    known = torch.tensor([[[1.0, 0], [0.9, 0.1]], [[0.0, 1], [0.1, 0.9]]])
    baseline, _ = supervised_contrastive_loss(known, torch.tensor([0, 1]))
    all_views = torch.cat([known, torch.tensor([[[1000.0, -1000], [-500, 500]]])])
    all_views.requires_grad_()
    actual, stats = supervised_contrastive_loss(all_views, torch.tensor([0, 1, -1]))
    torch.testing.assert_close(actual, baseline)
    assert stats["oos_rows_excluded"] == 1
    assert stats["anchors_with_distinct_row_positive"] == 0
    actual.backward()
    assert torch.count_nonzero(all_views.grad[-1]) == 0
    assert torch.count_nonzero(all_views.grad[:2]) > 0


@pytest.mark.parametrize("class_ids", [[-1, -1], [0, 1]])
def test_no_known_or_no_positive_anchors_produce_finite_connected_zero(class_ids):
    views = torch.randn(2, 1, 3, requires_grad=True)
    loss, stats = supervised_contrastive_loss(views, torch.tensor(class_ids))
    assert loss.item() == 0
    assert stats["anchors_with_positive"] == 0
    loss.backward()
    assert torch.isfinite(views.grad).all()
    assert torch.count_nonzero(views.grad) == 0


def test_two_views_of_only_one_row_cannot_supply_distinct_class_examples():
    views = torch.randn(1, 2, 3, requires_grad=True)
    loss, stats = supervised_contrastive_loss(views, torch.tensor([0]), row_ids=["a"])
    assert loss.item() == 0
    assert stats["anchors_with_positive"] == 2
    assert stats["anchors_with_distinct_row_positive"] == 0
    loss.backward()
    assert torch.isfinite(views.grad).all()


def test_float16_embeddings_are_normalized_and_scored_in_float32():
    views = torch.tensor(
        [[[60000.0, 0], [50000, 10000]], [[0.0, 60000], [10000, 50000]]],
        dtype=torch.float16,
        requires_grad=True,
    )
    loss, _ = supervised_contrastive_loss(views, torch.tensor([0, 1]))
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(views.grad).all()


def test_zero_weight_exactly_preserves_ce_loss_and_gradients():
    logits = torch.randn(2, 3, 4, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2], [-100, 1, 2]])
    views = torch.randn(2, 2, 3, requires_grad=True)
    baseline = masked_completion_ce(logits, labels)
    expected_gradient = torch.autograd.grad(baseline, logits, retain_graph=True)[0]
    contrastive, _ = supervised_contrastive_loss(views, torch.tensor([0, 1]))
    mixed = baseline + 0.0 * contrastive
    torch.testing.assert_close(mixed, baseline, rtol=0, atol=0)
    mixed.backward()
    torch.testing.assert_close(logits.grad, expected_gradient, rtol=0, atol=0)
    assert torch.count_nonzero(views.grad) == 0


def test_contrastive_validation_rejects_invalid_temperature_and_row_alignment():
    views = torch.randn(2, 2, 3)
    for temperature in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="temperature"):
            supervised_contrastive_loss(views, torch.tensor([0, 1]), temperature)
    with pytest.raises(ValueError, match="alignment"):
        supervised_contrastive_loss(views, torch.tensor([0]))
    with pytest.raises(ValueError, match="row ID"):
        supervised_contrastive_loss(views, torch.tensor([0, 1]), row_ids=["a"])
    with pytest.raises(ValueError, match="OOS"):
        supervised_contrastive_loss(views, torch.tensor([0, -2]))
