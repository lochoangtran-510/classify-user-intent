from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.deployment.manager import DeploymentManager
from intent_mlops.evaluation.promotion import (
    FrozenPromotionGate,
    PromotionEvidence,
    PromotionProtocolError,
    build_sensitivity_report,
    evaluate_frozen_policy,
    freeze_policy,
    load_frozen_policy,
)
from intent_mlops.orchestration.retraining import (
    RetrainingOrchestrator,
    _promotion_model_metrics,
)
from intent_mlops.registry.local import LocalModelRegistry
from intent_mlops.training.fake_backend import FakeTrainingBackend


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evidence(
    root: Path,
    stage: str = "stage1",
    forget: bool = False,
    new_labels: tuple[str, ...] = ("new_a", "new_b"),
) -> Path:
    root.mkdir(parents=True)
    old_rows = []
    for label in ("old_a", "old_b"):
        for index in range(20):
            old_rows.append(
                {
                    "sample_id": f"old-{label}-{index}",
                    "true_label": label,
                    "champion_label": label,
                    "candidate_label": "wrong" if forget else label,
                }
            )
    new_rows = []
    for label in new_labels:
        for index in range(20):
            new_rows.append(
                {
                    "sample_id": f"new-{label}-{index}",
                    "true_label": label,
                    "candidate_label": label,
                }
            )
    ood_rows = []
    for index in range(100):
        ood_rows.append(
            {
                "sample_id": f"ood-known-{index}",
                "is_ood": False,
                "champion_score": 0.05,
                "candidate_score": 0.04,
                "champion_is_ood": False,
                "candidate_is_ood": False,
            }
        )
    for index in range(40):
        ood_rows.append(
            {
                "sample_id": f"ood-positive-{index}",
                "is_ood": True,
                "champion_score": 0.9 if index < 35 else 0.1,
                "candidate_score": 0.95,
                "champion_is_ood": index < 35,
                "candidate_is_ood": True,
            }
        )
    manifest = {
        "evidence_version": "2.0",
        "comparison_id": f"benchmark-{stage}",
        "evaluation_mode": "development" if stage == "stage1" else "confirmatory",
        "champion_version": "champion-v1",
        "candidate_version": "candidate-v2",
        "expected_schema_version": f"{stage}-schema",
        "observed_schema_version": f"{stage}-schema",
        "schema_valid": True,
        "duplicate_count": 0,
        "leakage_count": 0,
        "old_intents": ["old_a", "old_b"],
        "new_intents": list(new_labels),
        "new_intent_train_counts": {label: 20 for label in new_labels},
        "new_intent_evaluation_counts": {label: 20 for label in new_labels},
        "train_evaluation_overlap_count": 0,
        "calibration": {
            "future_intent_samples": 0,
            "threshold_locked_before_evaluation": True,
            "candidate_threshold": 0.4,
        },
        "serving": {
            "invalid_output_rate": 0.0,
            "peak_vram_gb": 4.0,
            "candidate_p95_latency_ms": 110.0,
            "champion_p95_latency_ms": 100.0,
            "model_load_success": True,
            "api_smoke_test_passed": True,
        },
    }
    _write_json(root / "manifest.json", manifest)
    _write_jsonl(root / "old_predictions.jsonl", old_rows)
    _write_jsonl(root / "new_predictions.jsonl", new_rows)
    _write_jsonl(root / "ood_predictions.jsonl", ood_rows)
    return root


def _draft() -> dict:
    return {
        "policy_id": "test-policy",
        "development_protocol": "stage1-hidden-boundary",
        "bootstrap": {"resamples": 100, "confidence": 0.95, "seed": 42},
        "data_gate": {
            "min_new_samples_per_intent": 20,
            "min_validation_samples_per_new_intent": 10,
            "require_disjoint_train_validation": True,
        },
        "sensitivity": {
            "old_f1_margin": [0.01, 0.02],
            "new_f1_floor": [0.8, 0.9],
            "ood_f1_drop_margin": [0.0, 0.01],
            "fpr95_increase_margin": [0.0, 0.01],
            "known_fpr_budget": [0.03, 0.05],
            "p95_latency_ratio": [1.1, 1.2],
        },
        "operations": {
            "max_invalid_output_rate": 0.0,
            "max_peak_vram_gb": 15.0,
            "require_model_load": True,
            "require_api_smoke_test": True,
        },
    }


def _selection() -> dict:
    return {
        "selected": {
            "old_f1_margin": 0.01,
            "new_f1_floor": 0.9,
            "ood_f1_drop_margin": 0.0,
            "fpr95_increase_margin": 0.0,
            "known_fpr_budget": 0.03,
            "p95_latency_ratio": 1.1,
        }
    }


def test_development_evidence_freezes_a_generic_label_set_policy(tmp_path: Path) -> None:
    stage1 = PromotionEvidence.load(_evidence(tmp_path / "stage1"))
    report = build_sensitivity_report(_draft(), stage1)
    envelope = freeze_policy(_draft(), report, _selection(), frozen_at="2026-01-01T00:00:00+00:00")

    assert report["development_comparison_id"] == "benchmark-stage1"
    assert envelope["policy"]["status"] == "frozen"
    assert envelope["policy"]["scope"] == "generic_label_set_comparison"
    assert len(envelope["policy_sha256"]) == 64

    development_decision = evaluate_frozen_policy(
        envelope, stage1, allow_development_evidence=True
    )
    assert development_decision.evaluation_mode == "policy_development"

    with pytest.raises(PromotionProtocolError, match="development evidence"):
        evaluate_frozen_policy(envelope, stage1)


def test_exploratory_policy_cannot_be_used_for_confirmatory_evidence(tmp_path: Path) -> None:
    from intent_mlops.evaluation.promotion import evaluate_development_policy

    development = PromotionEvidence.load(_evidence(tmp_path / "development"))
    decision = evaluate_development_policy(_draft(), _selection()["selected"], development)
    assert decision.evaluation_mode == "policy_development"
    confirmatory = PromotionEvidence.load(_evidence(tmp_path / "confirmatory", stage="stage2"))
    with pytest.raises(PromotionProtocolError, match="frozen"):
        evaluate_development_policy(_draft(), _selection()["selected"], confirmatory)


def test_frozen_policy_accepts_stage2_without_future_calibration(tmp_path: Path) -> None:
    stage1 = PromotionEvidence.load(_evidence(tmp_path / "stage1"))
    report = build_sensitivity_report(_draft(), stage1)
    envelope = freeze_policy(_draft(), report, _selection(), frozen_at="2026-01-01T00:00:00+00:00")
    stage2 = PromotionEvidence.load(_evidence(tmp_path / "stage2", stage="stage2"))

    decision = evaluate_frozen_policy(envelope, stage2)

    assert decision.accepted
    assert set(decision.gates) == {
        "G1_data",
        "G2_old",
        "G3_new",
        "G4_ood",
        "G5_serving",
    }
    assert all(gate["accepted"] for gate in decision.gates.values())
    finalized = _promotion_model_metrics(decision, {"training_time_sec": 123.0})
    assert finalized.macro_f1 == 1.0
    assert finalized.ood_auroc == 1.0
    assert finalized.training_time_sec == 123.0


def test_generic_gate_accepts_one_new_intent_without_stage_size_assumption(
    tmp_path: Path,
) -> None:
    development = PromotionEvidence.load(_evidence(tmp_path / "development"))
    report = build_sensitivity_report(_draft(), development)
    envelope = freeze_policy(_draft(), report, _selection(), frozen_at="2026-01-01T00:00:00+00:00")
    candidate = PromotionEvidence.load(
        _evidence(tmp_path / "candidate", stage="arbitrary", new_labels=("new_a",))
    )
    decision = evaluate_frozen_policy(envelope, candidate)
    assert decision.accepted
    assert decision.estimates["new"]["intent_count"] == 1


def test_frozen_policy_rejects_catastrophic_forgetting(tmp_path: Path) -> None:
    stage1 = PromotionEvidence.load(_evidence(tmp_path / "stage1"))
    report = build_sensitivity_report(_draft(), stage1)
    envelope = freeze_policy(_draft(), report, _selection(), frozen_at="2026-01-01T00:00:00+00:00")
    stage2 = PromotionEvidence.load(_evidence(tmp_path / "stage2", stage="stage2", forget=True))

    decision = evaluate_frozen_policy(envelope, stage2)

    assert not decision.accepted
    assert not decision.gates["G2_old"]["accepted"]


def test_future_intent_calibration_is_rejected(tmp_path: Path) -> None:
    evidence_dir = _evidence(tmp_path / "stage1")
    manifest = json.loads((evidence_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["calibration"]["future_intent_samples"] = 1
    _write_json(evidence_dir / "manifest.json", manifest)

    with pytest.raises(PromotionProtocolError, match="future intents leaked"):
        PromotionEvidence.load(evidence_dir)


def test_frozen_policy_hash_detects_mutation(tmp_path: Path) -> None:
    stage1 = PromotionEvidence.load(_evidence(tmp_path / "stage1"))
    report = build_sensitivity_report(_draft(), stage1)
    envelope = freeze_policy(_draft(), report, _selection(), frozen_at="2026-01-01T00:00:00+00:00")
    envelope["policy"]["selected"]["old_f1_margin"] = 0.5
    path = tmp_path / "tampered-policy.json"
    _write_json(path, envelope)

    with pytest.raises(PromotionProtocolError, match="hash is invalid"):
        load_frozen_policy(path)


def test_retraining_orchestrator_uses_frozen_policy_and_records_lineage(
    tmp_path: Path,
) -> None:
    stage1 = PromotionEvidence.load(_evidence(tmp_path / "stage1"))
    report = build_sensitivity_report(_draft(), stage1)
    envelope = freeze_policy(_draft(), report, _selection(), frozen_at="2026-01-01T00:00:00+00:00")
    policy_path = tmp_path / "frozen-policy.json"
    _write_json(policy_path, envelope)
    evidence_dir = _evidence(tmp_path / "stage2", stage="stage2")

    input_dir = tmp_path / "training-input"
    input_dir.mkdir()
    _write_jsonl(
        input_dir / "train.jsonl",
        [
            {
                "sample_id": f"train-{label}-{index}",
                "text": "x",
                "label": label,
            }
            for label in ("new_a", "new_b")
            for index in range(20)
        ],
    )
    _write_jsonl(
        input_dir / "validation.jsonl",
        [
            {
                "sample_id": f"validation-{label}-{index}",
                "text": "x",
                "label": label,
            }
            for label in ("new_a", "new_b")
            for index in range(10)
        ],
    )
    _write_jsonl(
        input_dir / "replay.jsonl",
        [{"sample_id": "replay-old-a", "text": "x", "label": "old_a"}],
    )
    _write_json(
        input_dir / "label_schema.json",
        {
            "schema_version": "stage2-schema",
            "intents": [
                {"name": "old_a"},
                {"name": "old_b"},
                {"name": "new_a"},
                {"name": "new_b"},
            ],
        },
    )
    _write_json(
        input_dir / "parent_model.json",
        {
            "base_model": "Qwen/Qwen3-4B-Instruct-2507",
            "model_version": "candidate-v2",
            "data_version": "stage2-data",
            "replay_version": "stage2-replay",
            "supported_intents": ["old_a", "old_b"],
        },
    )
    (input_dir / "training_config.yaml").write_text("strategy: qlora\n")
    required_artifacts = (
        "train.jsonl",
        "validation.jsonl",
        "replay.jsonl",
        "label_schema.json",
        "parent_model.json",
        "training_config.yaml",
    )
    _write_json(
        input_dir / "promotion_data_manifest.json",
        {
                "champion_version": "candidate-v2",
                "candidate_version": "candidate-v3",
                "comparison_id": "candidate-v2--candidate-v3",
            "expected_schema_version": "stage2-schema",
            "observed_schema_version": "stage2-schema",
            "schema_valid": True,
            "duplicate_count": 0,
            "leakage_count": 0,
            "unconfirmed_intent_samples": 0,
            "old_intents": ["old_a", "old_b"],
            "new_intents": ["new_a", "new_b"],
            "new_intent_train_counts": {"new_a": 20, "new_b": 20},
            "new_intent_validation_counts": {"new_a": 10, "new_b": 10},
                "training_validation_overlap_count": 0,
                "training_policy_sha256": "training-policy",
            "artifact_sha256": {name: _sha256(input_dir / name) for name in required_artifacts},
        },
    )
    repository = SQLiteRepository(tmp_path / "app.db")
    repository.initialize()
    orchestrator = RetrainingOrchestrator(
        repository=repository,
        trainer=FakeTrainingBackend(),
        quality_gate=None,
        registry=LocalModelRegistry(tmp_path / "registry.json"),
        deployment=DeploymentManager(tmp_path / "deployment.json"),
        promotion_gate=FrozenPromotionGate(policy_path),
    )

    outcome = orchestrator.execute(
        input_dir,
        tmp_path / "bundle",
        promotion_evidence_dir=evidence_dir,
    )

    assert outcome.status == "DEPLOYED"
    assert outcome.quality_gate.accepted
    assert outcome.registered_model is not None
    assert outcome.registered_model.metadata["promotion_policy_sha256"] == envelope["policy_sha256"]
    assert (tmp_path / "bundle" / "promotion_decision.json").is_file()

    validation_path = input_dir / "validation.jsonl"
    rows = validation_path.read_text(encoding="utf-8").replace(
        "validation-new_a-0", "train-new_a-0", 1
    )
    validation_path.write_text(rows, encoding="utf-8")
    data_manifest = json.loads(
        (input_dir / "promotion_data_manifest.json").read_text(encoding="utf-8")
    )
    data_manifest["artifact_sha256"]["validation.jsonl"] = _sha256(validation_path)
    _write_json(input_dir / "promotion_data_manifest.json", data_manifest)
    with pytest.raises(PromotionProtocolError, match="train_validation_disjoint"):
        FrozenPromotionGate(policy_path).validate_training_input(input_dir)


def test_mlflow_development_rejection_keeps_champion_and_training_run(tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    from intent_mlops.domain import ModelMetrics
    from intent_mlops.evaluation.promotion import evaluate_development_policy
    from intent_mlops.registry.mlflow_backend import MLflowModelRegistry
    from intent_mlops.training.contracts import ContinualTrainingOutputContract

    bundle = tmp_path / "candidate"
    (bundle / "adapter").mkdir(parents=True)
    for name in ContinualTrainingOutputContract.required_files:
        (bundle / name).write_text("{}")
    metrics = dict.fromkeys(ContinualTrainingOutputContract.required_metrics, 0.9)
    _write_json(bundle / "metrics.json", metrics)
    training = dict.fromkeys(ContinualTrainingOutputContract.required_manifest, "fixture")
    training.update(model_version="candidate-v2", initialized_from_champion_adapter=True,
                    promotion_evaluation_performed=False,
                    ood_metrics_status="pending_frozen_promotion_evaluation")
    _write_json(bundle / "training_manifest.json", training)
    promotion = tmp_path / "promotion"
    evidence_dir = _evidence(promotion / "evidence", forget=True)
    manifest = json.loads((evidence_dir / "manifest.json").read_text())
    manifest["evaluated_adapter_sha256"] = _sha256(bundle / "adapter/adapter_model.safetensors")
    _write_json(evidence_dir / "manifest.json", manifest)
    decision = evaluate_development_policy(_draft(), _selection()["selected"], PromotionEvidence.load(evidence_dir))
    assert not decision.accepted
    _write_json(promotion / "decision.json", {**decision.to_dict(), "policy_frozen": False})
    registry = MLflowModelRegistry(f"sqlite:///{tmp_path / 'tracking.db'}", "test-model",
                                  artifact_root=tmp_path / "artifacts")
    champion = registry.register_candidate(bundle, ModelMetrics(.9, .9, .9, .9, .9, .1, 0, 1),
                                           {"source_model_version": "champion-v1"})
    registry.promote(champion)
    training_run = registry.log_continual_training(bundle)
    model = registry.log_development_decision(bundle, promotion)
    assert model.run_id == training_run
    assert model.metadata["evaluation_status"] == "rejected"
    assert registry.get_alias("champion").run_id == champion.run_id
    assert registry.get_alias("candidate").run_id == training_run
    assert registry.log_development_decision(bundle, promotion).version == model.version
    assert len(registry.list_versions()) == 2
    assert registry.client.get_run(training_run).data.metrics["old_intent_f1"] == 0
    rows_path = evidence_dir / "old_predictions.jsonl"
    rows_path.write_text(rows_path.read_text().replace('"candidate_label": "wrong"', '"candidate_label": "old_a"', 1))
    with pytest.raises(ValueError, match="Evidence changed"):
        registry.log_development_decision(bundle, promotion)
