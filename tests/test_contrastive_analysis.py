import json

import numpy as np
import pytest

from intent_mlops.inference.batch import sha256_file
from pipelines.analyze_contrastive_stage1 import (
    measure_candidate,
    read_prototypes,
    screening_checks,
    validate_features,
)


def write_half_tensor(path, array):
    data = np.asarray(array, dtype="<f2").tobytes()
    header = json.dumps(
        {"prototypes": {"dtype": "F16", "shape": list(array.shape), "data_offsets": [0, len(data)]}}
    ).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + data)


def test_generation_metrics_use_actual_decoder_and_calibration_uses_known_only():
    labels = ["a", "b"] * 100 + ["hidden", "oos"] + ["a", "b", "hidden", "oos"]
    truth = [{"original_label": label} for label in labels]
    calibration = np.array([True] * 202 + [False] * 4)
    scores = np.r_[np.linspace(0.01, 0.2, 200), 0.95, 0.99, 0.02, 0.03, 0.8, 0.9]
    # Distances imply correct known prototype labels. Decoder swaps those labels.
    matrix = np.column_stack([scores, scores + 0.1])
    generated = np.array(["b" if label == "a" else "a" for label in labels])
    parent = {
        "config": {"known_false_positive_budget": 0.03, "confidence": 0.95},
        "old_labels": ["a", "hidden"],
        "new_labels": ["b"],
    }
    measured, _ = measure_candidate(matrix, generated, truth, calibration, ["hidden"], parent)
    assert measured["calibration_known_n"] == 200
    assert measured["raw_generated_old_macro_f1"] == 0
    assert measured["raw_generated_new_macro_f1"] == 0
    for metrics in measured["methods"].values():
        assert metrics["threshold"] <= 0.21
        assert metrics["generated_old_macro_f1"] == 0
        assert metrics["generated_new_macro_f1"] == 0
        assert metrics["pseudo"]["flagged"] == 1
        assert "prototype_old_macro_f1" not in metrics
    # Hidden/OOS calibration scores cannot influence either threshold.
    matrix[200:202] = -10
    changed, _ = measure_candidate(matrix, generated, truth, calibration, ["hidden"], parent)
    assert changed["methods"] == measured["methods"]


def test_screening_requires_all_folds_and_valid_updates_and_classification():
    def metrics(detected):
        return {
            "known_fpr_upper": 0.02,
            "pseudo": {"flagged": detected},
            "ood_f1": 0.8,
            "generated_old_macro_f1": 0.9,
            "generated_new_macro_f1": 0.85,
        }

    folds = [
        {
            "valid_pair": True,
            "arms": {
                "masked_ce": {"methods": {"tolerance_95pct": metrics(128)}},
                "masked_ce_supcon": {"methods": {"tolerance_95pct": metrics(130)}},
            },
        }
        for _ in range(5)
    ]
    config = {
        "primary_calibration": "tolerance_95pct",
        "screening": {
            "known_fpr_upper_all_folds_below": 0.03,
            "pseudo_total_strictly_above_frozen_tolerance": 641,
        },
    }
    assert all(screening_checks(folds, config).values())
    folds[4]["valid_pair"] = False
    folds[4]["arms"]["masked_ce_supcon"]["methods"]["tolerance_95pct"].update(
        known_fpr_upper=0.03, generated_new_macro_f1=0.84, ood_f1=0.79
    )
    result = screening_checks(folds, config)
    assert not result["all_pairs_have_zero_skipped_optimizer_updates"]
    assert not result["known_fpr_upper_all_folds_below_3pct"]
    assert not result["generated_old_new_f1_each_fold_at_least_matched_ce"]
    assert not result["ood_f1_each_fold_at_least_matched_ce"]
    assert result["pseudo_total_strictly_above_matched_ce"]


@pytest.fixture
def features(tmp_path):
    root = tmp_path / "features"
    root.mkdir()
    embedding = np.zeros((2, 2560), dtype=np.float32)
    embedding[0, 0] = embedding[1, 1] = 1
    np.save(root / "embeddings.npy", embedding)
    np.save(root / "reference_embeddings.npy", embedding)
    np.save(root / "distances.npy", 1 - embedding @ embedding.T)
    write_half_tensor(root / "prototypes.safetensors", embedding)
    for file, value in {
        "event_ids.json": ["e1", "e2"],
        "labels.json": ["a", "b"],
        "reference_ids.json": ["t1", "t2"],
        "reference_labels.json": ["a", "b"],
    }.items():
        (root / file).write_text(json.dumps(value))
    generated = [
        {"source_sample_id": "e1", "generated_label": "b"},
        {"source_sample_id": "e2", "generated_label": "a"},
    ]
    (root / "generated_predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in generated)
    )
    manifest = {
        "episode": "fold_1",
        "arm": "masked_ce",
        "lock_sha256": "lock",
        "payload_sha256": "payload",
        "adapter_sha256": "adapter",
        "prototype_counts": {"known": 2},
        "prototype_source": "episode_finetune_rows_only",
        "pooling": "last_prompt_token",
        "system_prompt": "stage0",
        "test_accessed": False,
        "training_performed": False,
        "audit_labels_accessed": False,
        "transformer_only_forward_parity_max_abs": 0,
        "artifact_sha256": {p.name: sha256_file(p) for p in root.iterdir()},
        "generation": {
            "prediction_source": "actual_greedy_constrained_generation",
            "system_prompt": "stage0",
            "candidate_labels": ["a", "b"],
            "oos_in_decoder": False,
            "teacher_forced": False,
            "do_sample": False,
            "max_new_tokens": 32,
            "row_count": 2,
            "maximum_legal_label_tokens": 3,
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    plan = {
        "payload_sha256": "payload",
        "episode_counts": {"fold_1": {"prototype": {"known": 2}}},
        "config": {"prototype_math_max_abs": 1e-4, "distance_math_max_abs": 3e-6},
    }
    episode = {
        "labels": ["a", "b"],
        "prototype": [
            {"source_sample_id": "t1", "label": "a"},
            {"source_sample_id": "t2", "label": "b"},
        ],
    }
    return tmp_path, manifest, (plan, episode)


def load_feature_fixture(fixture):
    root, _, (plan, episode) = fixture
    return validate_features(
        root,
        "fold_1",
        "masked_ce",
        plan,
        episode,
        ["e1", "e2"],
        {"adapter_sha256": "adapter"},
        "lock",
    )


def rehash(fixture, name):
    root, manifest, _ = fixture
    manifest["artifact_sha256"][name] = sha256_file(root / "features" / name)
    (root / "features/manifest.json").write_text(json.dumps(manifest))


def test_valid_features_keep_decoder_predictions_separate_from_nearest_prototype(features):
    matrix, predictions, numerical = load_feature_fixture(features)
    assert list(predictions) == ["b", "a"]
    assert list(matrix.argmin(axis=1)) == [0, 1]
    assert numerical["distance_max_abs"] == 0


def test_features_reject_inconsistent_distances_even_after_rehash(features):
    root, _, _ = features
    np.save(root / "features/distances.npy", np.ones((2, 2), dtype=np.float32))
    rehash(features, "distances.npy")
    with pytest.raises(ValueError, match="numerical consistency"):
        load_feature_fixture(features)


def test_features_reject_swapped_reference_ids_even_after_rehash(features):
    root, _, _ = features
    (root / "features/reference_ids.json").write_text('["t2", "t1"]')
    rehash(features, "reference_ids.json")
    with pytest.raises(ValueError, match="Reference ID"):
        load_feature_fixture(features)


def test_features_reject_teacher_forced_generation(features):
    root, manifest, _ = features
    manifest["generation"]["teacher_forced"] = True
    (root / "features/manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="serving generation"):
        load_feature_fixture(features)


def test_half_tensor_parser_rejects_truncation_and_unexpected_dtype(tmp_path):
    path = tmp_path / "prototype.safetensors"
    write_half_tensor(path, np.array([[1.0, 0]]))
    np.testing.assert_equal(read_prototypes(path, (1, 2)), [[1, 0]])
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="format"):
        read_prototypes(path, (1, 2))
    write_half_tensor(path, np.array([[1.0, 0]]))
    path.write_bytes(path.read_bytes().replace(b'"F16"', b'"F32"'))
    with pytest.raises(ValueError, match="format"):
        read_prototypes(path, (1, 2))
