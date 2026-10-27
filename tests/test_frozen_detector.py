import importlib.util
import json

import numpy as np
import pytest

from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.frozen_detector import nearest, novelty_scores
from pipelines.run_frozen_detector import evaluate_score, load_reference, prepare, verify_lock
from pipelines.run_intent_exclusion import measure


def circle(angles):
    angles = np.asarray(angles)
    return np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32)


def test_exact_knn_and_density_ratio_match_independent_small_calculation():
    reference = circle([0, 0.1, 0.3, 0.6, 0.9, 1.5])
    query = circle([0.05, 0.4, 2])
    pairs = 1 - np.clip(reference @ reference.T, -1, 1)
    np.fill_diagonal(pairs, np.inf)
    radii = np.sort(pairs, axis=1)[:, :2].mean(1, dtype=np.float64)
    expected_raw, expected_ratio = [], []
    for value in query:
        distances = 1 - np.clip(reference @ value, -1, 1)
        neighbors = sorted(range(len(reference)), key=lambda i: (distances[i], i))[:2]
        raw = distances[neighbors].mean(dtype=np.float64)
        expected_raw.append(raw)
        expected_ratio.append(raw / radii[neighbors].mean())
    tested = novelty_scores(reference, query, k=2, batch_size=2)
    np.testing.assert_allclose(tested["knn_mean_cosine"], expected_raw, atol=1e-7)
    np.testing.assert_allclose(tested["knn_density_ratio"], expected_ratio, rtol=3e-5)


def test_self_exclusion_and_stable_ties_preserve_other_identical_references():
    reference = circle([0, 0, 0.5, -0.5])
    distances, indices = nearest(reference, reference, 1, self_reference=True, batch_size=2)
    assert indices[0, 0] == 1
    assert indices[1, 0] == 0
    assert distances[0, 0] == 0
    assert np.all(indices[:, 0] != np.arange(4))
    assert nearest(circle([0]), reference, 2)[1].tolist() == [[0, 1]]
    scores = novelty_scores(reference, circle([0]), k=1)
    assert np.isfinite(scores["knn_density_ratio"]).all()


def test_queries_do_not_change_fitted_reference_density():
    reference = circle([0, 0.1, 0.3, 0.6, 0.9, 1.5])
    one = novelty_scores(reference, circle([0.25]), k=2)
    mixed = novelty_scores(reference, circle([0.25, 2, 2.5]), k=2)
    for arm in one:
        np.testing.assert_allclose(one[arm][0], mixed[arm][0], rtol=1e-5)
    with pytest.raises(ValueError, match="unit normalized"):
        novelty_scores(reference * 2, circle([0.1]), k=2)
    with pytest.raises(ValueError, match="neighbor count"):
        novelty_scores(reference, circle([0.1]), k=len(reference))


def test_metric_baseline_and_calibration_ignore_hidden_oos_and_audit_scores():
    truth = (
        [{"original_label": "a"}] * 400
        + [{"original_label": "b"}] * 40
        + [{"original_label": "oos"}] * 20
    )
    calibration = np.array(
        [True] * 200 + [False] * 200 + [True] * 20 + [False] * 20 + [True] * 10 + [False] * 10
    )
    scores = np.concatenate([np.linspace(0.1, 0.3, 400), np.full(40, 0.6), np.full(20, 0.9)])
    nearest_labels = np.array(["a"] * len(truth))
    parent = {
        "config": {"known_false_positive_budget": 0.03, "confidence": 0.95},
        "old_labels": ["a"],
        "new_labels": ["b"],
    }
    baseline = evaluate_score(scores, nearest_labels, truth, calibration, ["b"], parent)
    assert (
        baseline["methods"]
        == measure(scores[:, None], ["a"], truth, calibration, ["b"], parent)["methods"]
    )
    changed = scores.copy()
    changed[200:] = 9
    tested = evaluate_score(changed, nearest_labels, truth, calibration, ["b"], parent)
    for method in baseline["methods"]:
        assert baseline["methods"][method]["threshold"] == tested["methods"][method]["threshold"]


@pytest.mark.local_artifact("runtime/experiments/intent-exclusion-development-v4/lock.json")
def test_real_lock_keeps_adapter_corpora_and_worker_separate_from_audit(tmp_path):
    destination = tmp_path / "detector"
    plan = prepare(destination, owner="test-owner", slug="test-detector")
    assert verify_lock(destination)[0] == plan
    data = json.loads((destination / "payload.json").read_text())
    assert "evaluation" not in data
    assert "calibration_ids" not in data
    assert "original_label" not in (destination / "payload.json").read_text()
    for name in plan["episodes"]:
        rows = [r for r in data["reference"] if r["label"] not in data["hidden_intents"][name]]
        assert len(rows) == sum(plan["reference_counts"][name].values())
        assert all(r["label"] != "oos" for r in rows)
    path = destination / "job/run.py"
    spec = importlib.util.spec_from_file_location("frozen_worker", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    assert worker.payload() == data
    assert path.stat().st_size < 1_000_000
    assert "Trainer(" not in path.read_text()
    assert "is_trainable=False" in path.read_text()
    metadata = json.loads((destination / "job/kernel-metadata.json").read_text())
    assert metadata["kernel_sources"] == [plan["parent_kernel"]]
    assert metadata["is_private"] is True
    with pytest.raises(ValueError, match="never overwrite"):
        prepare(destination)
    path.write_text("tampered")
    with pytest.raises(ValueError, match="Job changed"):
        verify_lock(destination)


def test_reference_verifier_rejects_contamination_and_alignment(tmp_path):
    root = tmp_path / "fold_1"
    root.mkdir()
    rows = [{"source_sample_id": f"train-{i}", "label": "a"} for i in range(3)]
    np.save(root / "reference_embeddings.npy", circle([0, 0.2, 0.4]))
    (root / "reference_ids.json").write_text(json.dumps([r["source_sample_id"] for r in rows]))
    (root / "reference_labels.json").write_text(json.dumps(["a"] * 3))
    plan = {
        "payload_sha256": "payload",
        "parent_lock_sha256": "parent",
        "parent_files": {"fold_1": {"stage1/adapter_model.safetensors": "adapter"}},
        "reference_counts": {"fold_1": {"a": 3}},
        "config": {"prototype_parity_max_abs": 0.0005, "distance_parity_max_abs": 0.0003},
    }
    manifest = {
        "episode": "fold_1",
        "lock_sha256": "lock",
        "payload_sha256": "payload",
        "parent_lock_sha256": "parent",
        "adapter_sha256": "adapter",
        "parent_files": plan["parent_files"]["fold_1"],
        "reference_counts": {"a": 3},
        "pooling": "last_prompt_token",
        "system_prompt": "stage0",
        "training_performed": False,
        "test_accessed": False,
        "evaluation_inference_performed": False,
        "audit_labels_accessed": False,
        "prototype_parity_max_abs": 0,
        "distance_parity_max_abs": 0,
        "artifact_sha256": {p.name: sha256_file(p) for p in root.iterdir()},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert load_reference(tmp_path, "fold_1", plan, "lock", rows, 2)[0].shape == (3, 2)
    manifest["training_performed"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="lineage mismatch"):
        load_reference(tmp_path, "fold_1", plan, "lock", rows, 2)
    manifest["training_performed"] = False
    manifest["prototype_parity_max_abs"] = float("nan")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="parity mismatch"):
        load_reference(tmp_path, "fold_1", plan, "lock", rows, 2)
    manifest["prototype_parity_max_abs"] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="row alignment"):
        load_reference(tmp_path, "fold_1", plan, "lock", list(reversed(rows)), 2)


@pytest.mark.local_artifact("runtime/experiments/intent-exclusion-development-v4/lock.json")
def test_analysis_recovers_baseline_and_rejects_a_non_improving_primary(tmp_path, monkeypatch):
    """Mock extraction/scoring only; synthetic result remains in pytest's temp folder."""
    import pipelines.run_frozen_detector as pipeline

    destination = tmp_path / "detector"
    plan = prepare(destination, owner="test-owner", slug="test-analysis")
    output = tmp_path / "synthetic-extraction"
    output.mkdir()
    (output / "complete.json").write_text(
        json.dumps(
            {
                "lock_sha256": sha256_file(destination / "lock.json"),
                "episodes": plan["episodes"],
            }
        )
    )
    (output / "execution.json").write_text(
        json.dumps(
            {
                "script_sha256": sha256_file(destination / "job/run.py"),
            }
        )
    )
    # Artifact validation has dedicated tests above. Here the new scores deliberately
    # equal the actual cached baseline, so no improvement may be reported.
    monkeypatch.setattr(
        pipeline,
        "load_reference",
        lambda *args: (
            circle([0, 0.1]),
            {"prototype_parity_max_abs": 0, "distance_parity_max_abs": 0},
        ),
    )
    names = iter(plan["episodes"])

    def baseline_scores(*args, **kwargs):
        matrix = np.load(pipeline.PARENT_OUTPUT / next(names) / "features/distances.npy")
        return {
            "knn_mean_cosine": matrix.min(1).astype(float),
            "knn_density_ratio": matrix.min(1).astype(float),
        }

    monkeypatch.setattr(pipeline, "novelty_scores", baseline_scores)
    result = pipeline.analyze(destination, output)
    assert (
        result["aggregate"]["prototype_cosine"]["current_quantile_3pct"]["pseudo_detected"] == 745
    )
    assert result["aggregate"]["knn_density_ratio"]["tolerance_95pct"]["pseudo_detected"] == 641
    assert result["primary_screening"]["known_fpr_upper_all_folds_below_3pct"] is True
    assert result["primary_screening"]["pseudo_detected_total_exceeds_745"] is False
    assert result["primary_screening_passed"] is False
    assert result["promotion_eligible"] is False
    assert (
        json.loads((destination / "results.json").read_text())["primary_score"]
        == "knn_density_ratio"
    )
    with pytest.raises(ValueError, match="Preserve existing results"):
        pipeline.analyze(destination, output)
