"""Boundary math, leakage separation, and a synthetic no-improvement pipeline check."""

import copy
import json
from dataclasses import asdict, dataclass

import numpy as np
import pytest

from intent_mlops.retraining.frozen_boundary import DiagonalBoundary, fit_boundary
from pipelines import run_frozen_boundary as pipeline
from pipelines.analyze_contrastive_stage1 import measure_candidate


def circle(angles):
    angles = np.asarray(angles)
    return np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32)


def test_boundary_matches_independent_eigendecomposition_and_variance_formula():
    reference = circle([0, 0.1, 0.3, 0.7, 1.1, 1.8, 2.0])
    names = np.array(["a"] * 4 + ["b"] * 3)
    query = circle([0.2, 0.8, 2.2])
    model = fit_boundary(reference, names, ["a", "b"], n_components=2, prior_dof=3)
    x = reference.astype(float)
    center = x.mean(0)
    _, vectors = np.linalg.eigh(np.cov(x, rowvar=False))
    z = (x - center) @ vectors
    q = (query.astype(float) - center) @ vectors
    means = np.stack([z[names == label].mean(0) for label in ["a", "b"]])
    sums = np.stack(
        [((z[names == label] - means[i]) ** 2).sum(0) for i, label in enumerate(["a", "b"])]
    )
    pooled = sums.sum(0) / 5
    variances = (sums + 3 * pooled) / np.array([[6], [5]])
    residual = (q[:, None] - means) ** 2
    assigned = residual.sum(2).argmin(1)
    expected = np.array([np.mean(residual[i, c] / variances[c]) for i, c in enumerate(assigned)])
    scores, selected = model.score(query)
    np.testing.assert_array_equal(selected, assigned)
    np.testing.assert_allclose(scores, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(model.variances[:, ::-1], variances, rtol=1e-10)


def test_scoring_uses_euclidean_assignment_not_minimum_mahalanobis_and_keeps_ties():
    model = DiagonalBoundary(
        labels=np.array(["a", "b"]),
        mean=np.zeros(2),
        components=np.eye(2),
        centers=np.array([[1.0, 0.0], [-1.0, 0.0]]),
        variances=np.array([[0.01, 0.01], [100.0, 100.0]]),
        pooled_variance=np.ones(2),
        counts=np.array([3, 3]),
        explained_variance_ratio=np.ones(2) / 2,
    )
    query = circle([0.1])
    scores, assigned = model.score(query)
    assert assigned.tolist() == [0]
    assert scores[0] > ((query[0] - model.centers[1]) ** 2 / model.variances[1]).mean()
    assert model.score(np.array([[0.0, 1.0]], dtype=np.float32))[1].tolist() == [0]


def test_query_batch_cannot_change_model_or_another_query_score():
    reference = circle([0, 0.1, 0.3, 1.0, 1.3, 1.6])
    model = fit_boundary(reference, ["a"] * 3 + ["b"] * 3, ["a", "b"], n_components=2)
    before = {k: v.copy() for k, v in asdict(model).items()}
    one = model.score(circle([0.2]))
    many = model.score(circle([0.2, 2.5, 3.1]))
    np.testing.assert_allclose(one[0][0], many[0][0], rtol=1e-12)
    for key, value in before.items():
        np.testing.assert_array_equal(getattr(model, key), value)


def test_singleton_and_zero_within_class_variance_have_finite_scores():
    model = fit_boundary(circle([0, 0, 1]), ["a", "a", "b"], ["a", "b"], n_components=1)
    np.testing.assert_array_equal(model.variances, [[1e-8], [1e-8]])
    assert np.isfinite(model.score(circle([0.2, 2]))[0]).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_components": 4},
        {"prior_dof": 0},
        {"variance_floor": 0},
        {"assignment": "minimum_mahalanobis"},
        {"pca_solver": "full"},
    ],
)
def test_invalid_configuration_fails(kwargs):
    options = {"n_components": 2, **kwargs}
    with pytest.raises(ValueError, match="configuration"):
        fit_boundary(circle([0, 0.1, 1, 1.1]), ["a", "a", "b", "b"], ["a", "b"], **options)


def test_rejects_oos_unregistered_labels_or_non_normalized_embeddings():
    reference = circle([0, 0.1, 1, 1.1])
    for names in [["a", "a", "b", "oos"], ["a", "b"]]:
        with pytest.raises(ValueError, match="retained known"):
            fit_boundary(reference, names, ["a", "b"], n_components=2)
    with pytest.raises(ValueError, match="unit normalized"):
        fit_boundary(reference * 2, ["a", "a", "b", "b"], ["a", "b"], n_components=2)


def test_calibration_ignores_unknown_and_audit_and_preserves_generated_labels():
    labels = ["old"] * 400 + ["new"] * 400 + ["hidden"] * 40 + ["oos"] * 20
    truth = [{"original_label": label} for label in labels]
    calibration = np.array(
        ([True] * 200 + [False] * 200) * 2 + [True] * 20 + [False] * 20 + [True] * 10 + [False] * 10
    )
    scores = np.linspace(0, 1, len(labels))
    generated = np.asarray(["new"] * len(labels))  # Deliberately wrong on old.
    parent = {
        "config": {"known_false_positive_budget": 0.03, "confidence": 0.95},
        "old_labels": ["old"],
        "new_labels": ["new"],
    }
    first, _ = measure_candidate(scores[:, None], generated, truth, calibration, ["hidden"], parent)
    changed = scores.copy()
    changed[~calibration | np.isin(labels, ["hidden", "oos"])] = 100
    second, _ = measure_candidate(
        changed[:, None],
        generated,
        truth,
        calibration,
        ["hidden"],
        parent,
    )
    assert first["raw_generated_old_macro_f1"] == second["raw_generated_old_macro_f1"] == 0
    assert first["raw_generated_new_macro_f1"] == second["raw_generated_new_macro_f1"] == 1
    for method in first["methods"]:
        assert first["methods"][method]["threshold"] == second["methods"][method]["threshold"]


def test_screening_rejects_recall_gain_when_one_fold_breaks_fpr_or_f1():
    row = {
        "known_fpr_upper": 0.02,
        "pseudo": {"flagged": 10},
        "ood_f1": 0.8,
        "generated_old_macro_f1": 0.9,
        "generated_new_macro_f1": 0.9,
    }
    folds = [
        {
            "scores": {
                name: {"methods": {"tolerance_95pct": copy.deepcopy(row)}}
                for name in [pipeline.BASELINE, pipeline.PRIMARY]
            }
        }
        for _ in range(5)
    ]
    config = {
        "primary_calibration": "tolerance_95pct",
        "screening": {"known_fpr_upper_all_folds_below": 0.03},
    }
    assert not pipeline.screening_checks(folds, config)["pseudo_total_strictly_above_matched_ce"]
    candidate = folds[4]["scores"][pipeline.PRIMARY]["methods"]["tolerance_95pct"]
    candidate["pseudo"]["flagged"] = 11
    assert all(pipeline.screening_checks(folds, config).values())
    candidate["known_fpr_upper"] = 0.03
    assert not pipeline.screening_checks(folds, config)["known_fpr_upper_all_folds_below_3pct"]
    candidate["known_fpr_upper"] = 0.02
    candidate["generated_new_macro_f1"] = 0.899999
    assert not pipeline.screening_checks(folds, config)[
        "generated_old_new_f1_each_fold_at_least_matched_ce"
    ]


@pytest.mark.local_artifact("runtime/experiments/contrastive-stage1-development-v1/lock.json")
def test_real_lineage_with_synthetic_identical_scores_fails_strict_improvement(
    tmp_path, monkeypatch
):
    """Exercise full I/O/metrics; synthetic scores stay in pytest's temporary directory."""
    destination = tmp_path / "synthetic-boundary"
    plan = pipeline.prepare(destination)
    assert pipeline.verify_lock(destination) == plan
    with pytest.raises(ValueError, match="never overwrite"):
        pipeline.prepare(destination)
    original = pipeline.validate_source_fold
    current = {}

    def validate(episode, context):
        result = original(episode, context)
        current["matrix"] = result[1]
        current["episode"] = episode
        return result

    @dataclass
    class SyntheticModel:
        labels: np.ndarray
        counts: np.ndarray
        explained_variance_ratio: np.ndarray

        def score(self, query):
            matrix = current["matrix"]
            assert len(query) == len(matrix)
            return matrix.min(axis=1).astype(float), matrix.argmin(axis=1)

    def fake_fit(reference, reference_labels, labels, **kwargs):
        assert reference_labels == [r["label"] for r in current["episode"]["prototype"]]
        assert set(reference_labels) == set(labels)
        assert not set(labels) & set(current["episode"]["hidden_intents"])
        assert len(reference) == len(reference_labels)
        return SyntheticModel(
            np.asarray(labels),
            np.array([reference_labels.count(l) for l in labels]),
            np.array([1.0]),
        )

    monkeypatch.setattr(pipeline, "validate_source_fold", validate)
    monkeypatch.setattr(pipeline, "fit_boundary", fake_fit)
    # The score phase must not open the labeled audit via the row loader.
    actual_loader = pipeline.load_rows
    monkeypatch.setattr(pipeline, "load_rows", lambda _: pytest.fail("Audit read during scoring"))
    pipeline.score(destination)
    monkeypatch.setattr(pipeline, "load_rows", actual_loader)
    report = pipeline.analyze(destination)
    assert report["source_baseline_metric_parity"]
    assert not report["primary_screening_passed"]
    for name in [pipeline.BASELINE, pipeline.PRIMARY]:
        assert report["aggregate"][name]["tolerance_95pct"]["pseudo_detected"] == 661
        assert report["aggregate"][name]["current_quantile_3pct"]["pseudo_detected"] == 747
    for fold in report["folds"]:
        assert fold["paired"]["tolerance_95pct"]["counts"]["gained"] == 0
        assert fold["paired"]["tolerance_95pct"]["counts"]["lost"] == 0
    with pytest.raises(ValueError, match="existing scoring"):
        pipeline.score(destination)
    with pytest.raises(ValueError, match="existing results"):
        pipeline.analyze(destination)
    scored = destination / "scoring/fold_1.scores.npz"
    with scored.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="Scoring artifact changed"):
        pipeline.verify_scores(destination, plan)
    (destination / "plan.json").write_text(json.dumps({**plan, "selection": "tampered"}))
    with pytest.raises(ValueError, match="plan changed"):
        pipeline.verify_lock(destination)
