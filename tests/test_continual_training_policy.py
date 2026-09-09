from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from intent_mlops.training.contracts import ContinualTrainingOutputContract, ContractError
from intent_mlops.training.policy import (
    build_training_sensitivity_report,
    freeze_training_policy,
    load_frozen_training_policy,
)


def _draft() -> dict:
    value = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/training_policy_stage1.yaml").read_text(
            encoding="utf-8"
        )
    )
    value["sensitivity"] = {
        "replay_per_old_intent": [0, 10],
        "min_train_samples_per_new_intent": [5, 10],
        "early_stopping_patience": [2, 3],
    }
    return value


def _row(replay: int, n_min: int, patience: int, *, passed: bool = True) -> dict:
    old_f1 = 0.90
    new_f1 = 0.80
    return {
        "replay_per_old_intent": replay,
        "min_train_samples_per_new_intent": n_min,
        "early_stopping_patience": patience,
        "old_validation_macro_f1": old_f1,
        "new_validation_macro_f1": new_f1,
        "harmonic_old_new_macro_f1": 2 * old_f1 * new_f1 / (old_f1 + new_f1),
        "promotion_passed": passed,
        "gpu_minutes": 30.0,
        "initialized_from_champion_adapter": True,
    }


def test_training_policy_is_hash_frozen_from_a_passing_observation(tmp_path: Path) -> None:
    draft = _draft()
    observations = [
        _row(0, 5, 2),
        _row(10, 10, 3),
    ]
    report = build_training_sensitivity_report(draft, observations)
    envelope = freeze_training_policy(
        draft,
        report,
        {
            "selected": {
                "replay_per_old_intent": 10,
                "min_train_samples_per_new_intent": 10,
                "early_stopping_patience": 3,
            }
        },
        frozen_at="2026-09-06T00:00:00+00:00",
    )
    assert envelope["policy"]["initialization"] == "champion_adapter"
    assert envelope["policy"]["data"]["replay_per_old_intent"] == 10
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(envelope), encoding="utf-8")
    assert load_frozen_training_policy(path) == envelope


def test_training_policy_rejects_invalid_harmonic_or_unobserved_selection() -> None:
    draft = _draft()
    bad = _row(0, 5, 2)
    bad["harmonic_old_new_macro_f1"] = 0.1
    with pytest.raises(ContractError, match="harmonic"):
        build_training_sensitivity_report(draft, [bad])

    report = build_training_sensitivity_report(draft, [_row(0, 5, 2)])
    with pytest.raises(ContractError, match="no single passing"):
        freeze_training_policy(
            draft,
            report,
            {
                "selected": {
                    "replay_per_old_intent": 10,
                    "min_train_samples_per_new_intent": 10,
                    "early_stopping_patience": 3,
                }
            },
            frozen_at="test",
        )


def test_candidate_contract_rejects_fake_ood_metrics(tmp_path: Path) -> None:
    bundle = tmp_path / "candidate"
    (bundle / "adapter").mkdir(parents=True)
    (bundle / "adapter/adapter_config.json").write_text("{}", encoding="utf-8")
    (bundle / "adapter/adapter_model.safetensors").write_bytes(b"adapter")
    (bundle / "label_schema.json").write_text("{}", encoding="utf-8")
    (bundle / "predictions.parquet").write_bytes(b"predictions")
    manifest = {
        "base_model": "qwen",
        "parent_model": "v0",
        "model_version": "v1",
        "data_version": "d1",
        "schema_version": "s1",
        "strategy": "QLORA_CONTINUAL",
        "replay_version": "r10",
        "initialized_from_champion_adapter": True,
        "promotion_evaluation_performed": False,
        "ood_metrics_status": "pending_frozen_promotion_evaluation",
        "training_policy_sha256": "training-policy",
    }
    (bundle / "training_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    metrics = {
        "macro_f1": 0.9,
        "old_intent_f1": 0.9,
        "new_intent_f1": 0.8,
        "harmonic_f1": 0.847,
        "forgetting": 0.0,
        "training_time_sec": 10.0,
    }
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    validated, _manifest = ContinualTrainingOutputContract().validate(bundle)
    assert validated["new_intent_f1"] == 0.8
    metrics["ood_auroc"] = 0.0
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ContractError, match="before promotion"):
        ContinualTrainingOutputContract().validate(bundle)
