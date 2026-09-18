from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.deployment.manager import DeploymentManager
from intent_mlops.evaluation.calibration import (
    CalibrationEvidence,
    FrozenCalibrationGate,
    OODThresholdStore,
)
from intent_mlops.evaluation.quality_gate import QualityGate
from intent_mlops.orchestration.retraining import RetrainingOrchestrator
from intent_mlops.registry.local import LocalModelRegistry
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.decision_store import RetrainDecisionStore
from intent_mlops.retraining.evidence import (
    RetrainEvidence,
    RetrainProtocolError,
    ReviewRecord,
    ReviewResult,
    ReviewStratum,
)
from intent_mlops.retraining.monitoring import (
    MonitoringBaselineStore,
    WindowObservation,
    assess_window,
    fit_stable_baseline,
)
from intent_mlops.retraining.performance import (
    KnownAuditPrediction,
    independent_audit_macro_f1_delta,
)
from intent_mlops.retraining.policy import (
    FrozenRetrainPolicy,
    RetrainAction,
    build_retrain_sensitivity_report,
    freeze_retrain_policy,
    load_frozen_retrain_policy,
)
from intent_mlops.retraining.review_selection import (
    ReviewCandidate,
    StratifiedReviewSelector,
)
from intent_mlops.retraining.state_machine import (
    RetrainStateMachine,
    RetrainWorkflowState,
)
from intent_mlops.training.fake_backend import FakeTrainingBackend


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _draft() -> dict:
    path = Path(__file__).parents[1] / "configs" / "retrain_policy_stage1.yaml"
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    value["policy_id"] = "test-retrain-policy"
    value["sensitivity"]["min_total_new_train_samples"].append(10)
    value["traffic_estimation"]["min_random_audit_reviews"] = 4
    value["recalibration_trigger"]["min_random_audit_reviews"] = 4
    value["calibration_gate"]["min_evaluation_known_samples"] = 10
    value["calibration_gate"]["min_evaluation_ood_samples"] = 5
    return value


def _selection() -> dict:
    return {
        "selected": {
            "window_size": 250,
            "alert_persistence_windows": 2,
            "review_budget_per_window": 50,
            "min_train_samples_per_new_intent": 5,
            "min_total_new_train_samples": 10,
            "unsupported_traffic_threshold": 0.05,
            "max_ready_wait_windows": 4,
            "cooldown_windows": 2,
            "min_requests_since_last_retrain": 500,
        }
    }


def _frozen_policy(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    selected = _selection()["selected"]
    observations = [{**selected, "promotion_passed": True, "false_alert_rate": 0.01}]
    draft = _draft()
    report = build_retrain_sensitivity_report(draft, observations)
    envelope = freeze_retrain_policy(
        draft,
        report,
        _selection(),
        frozen_at="2026-09-05T00:00:00+00:00",
    )
    path = tmp_path / "frozen-retrain.json"
    _write_json(path, envelope)
    return path


def _review(
    sample_id: str,
    result: ReviewResult,
    *,
    label: str | None = None,
    stratum: ReviewStratum = ReviewStratum.DISCOVERY,
) -> ReviewRecord:
    return ReviewRecord(
        sample_id=sample_id,
        stratum=stratum,
        result=result,
        source_model_version="v0",
        predicted_label=label,
        resolved_label=label,
        inclusion_probability=0.1 if stratum == ReviewStratum.RANDOM_AUDIT else None,
    )


def _evidence(
    reviews: tuple[ReviewRecord, ...] = (),
    *,
    window_reviews: tuple[ReviewRecord, ...] | None = None,
) -> RetrainEvidence:
    novelty = reviews if all(row.result == ReviewResult.NEW_INTENT for row in reviews) else ()
    current = reviews if window_reviews is None and not novelty else (window_reviews or ())
    labels = {str(row.resolved_label) for row in novelty}
    return RetrainEvidence(
        evidence_version="2.0",
        champion_version="v0",
        dataset_version="data-v0",
        schema_version="schema-v0",
        window_id="window-10",
        request_count=250,
        suspicious_request_count=30,
        oos_rate=0.12,
        low_conf_rate=0.15,
        consecutive_alert_windows=2,
        window_reviews=current,
        new_intent_reviews=novelty,
        new_intent_age_windows={label: 4 for label in labels},
        requests_since_last_retrain=1000,
        windows_since_last_retrain=3,
        training_policy_sha256="training-policy-hash",
        monitoring_baseline_sha256="baseline-hash",
    )


def test_monitoring_baseline_needs_enough_windows_and_is_model_versioned(
    tmp_path: Path,
) -> None:
    observations = [
        WindowObservation(f"w-{index}", "v0", 250, 0.02 + index / 100_000, 0.04)
        for index in range(100)
    ]
    with pytest.raises(RetrainProtocolError, match="at least 100"):
        fit_stable_baseline(observations[:30], baseline_version="baseline-v0")

    baseline = fit_stable_baseline(observations, baseline_version="baseline-v0")
    assessment = assess_window(WindowObservation("w-live", "v0", 250, 0.20, 0.04), baseline)
    assert assessment.anomalous
    assert assessment.consecutive_alert_windows == 1

    store = MonitoringBaselineStore(tmp_path / "baselines.json")
    store.save_and_activate(baseline)
    store.require_new_baseline("v1")
    assert store.active() is None
    assert store.state()["pending_champion_version"] == "v1"
    assert "v0" in store.state()["baselines"]


def test_review_selection_reserves_unbiased_random_audit() -> None:
    candidates = [
        ReviewCandidate(f"s-{index}", "v0", "known", index / 100, 0.9) for index in range(100)
    ]
    selection = StratifiedReviewSelector(20, audit_fraction=0.25, seed=9).select(candidates)
    assert selection.discovery_count == 15
    assert selection.audit_count == 5
    audit = [item for item in selection.selected if item.stratum == "RANDOM_AUDIT"]
    discovery = [item for item in selection.selected if item.stratum == "DISCOVERY"]
    assert {item.candidate.sample_id for item in audit}.isdisjoint(
        item.candidate.sample_id for item in discovery
    )
    assert {item.inclusion_probability for item in audit} == {0.05}
    assert all(item.inclusion_probability is None for item in discovery)


def test_new_intent_accumulator_is_idempotent_and_preserves_history(
    tmp_path: Path,
) -> None:
    store = NewIntentAccumulatorStore(tmp_path / "new-intents.json")
    record = _review("new-a-1", ReviewResult.NEW_INTENT, label="new-a")
    assert store.add(record, reviewed_at="2026-09-05T00:00:00+00:00")
    assert not store.add(record, reviewed_at="2026-09-05T00:00:00+00:00")
    assert store.counts() == {"new-a": 1}

    store.rollover_after_promotion(
        new_champion_version="v1", promoted_at="2026-09-06T00:00:00+00:00",
        supported_intents={"new-a"}
    )
    snapshot = store.snapshot()
    assert store.counts() == {}
    assert snapshot["active"]["champion_version"] == "v1"
    assert snapshot["history"][0]["intents"]["new-a"]["samples"]


def test_cooldown_and_candidate_lock_do_not_stop_review(tmp_path: Path) -> None:
    policy = FrozenRetrainPolicy(_frozen_policy(tmp_path))
    evidence = replace(
        _evidence(),
        candidate_in_flight=True,
        requests_since_last_retrain=0,
        windows_since_last_retrain=0,
    )
    decision = policy.decide(evidence, decided_at="2026-09-05T00:00:00+00:00")
    assert decision.action == RetrainAction.REVIEW_REQUIRED
    assert "RANDOM_AUDIT_EVIDENCE_REQUIRED" in decision.reason_codes


def test_enough_new_data_requests_retrain_but_guards_only_block_launch(
    tmp_path: Path,
) -> None:
    reviews = tuple(
        _review(f"{label}-{index}", ReviewResult.NEW_INTENT, label=label)
        for label in ("new-a", "new-b")
        for index in range(5)
    )
    policy = FrozenRetrainPolicy(_frozen_policy(tmp_path))
    ready = _evidence(reviews)
    assert policy.decide(ready).action == RetrainAction.RETRAIN_REQUEST

    locked = replace(ready, candidate_in_flight=True)
    assert policy.decide(locked).action == RetrainAction.ACCUMULATE_ONLY

    cooldown = replace(ready, requests_since_last_retrain=100, windows_since_last_retrain=1)
    assert policy.decide(cooldown).action == RetrainAction.ACCUMULATE_ONLY

    failed = replace(ready, last_failed_payload_sha256=ready.retrain_payload_sha256)
    assert policy.decide(failed).action == RetrainAction.ACCUMULATE_ONLY


def test_recalibration_uses_random_audit_not_top_ood_reviews(tmp_path: Path) -> None:
    policy = FrozenRetrainPolicy(_frozen_policy(tmp_path))
    targeted = tuple(
        _review(f"d-{index}", ReviewResult.EXISTING_INTENT, label="known") for index in range(20)
    )
    assert policy.decide(_evidence(window_reviews=targeted)).action == RetrainAction.REVIEW_REQUIRED

    audited = tuple(
        _review(
            f"a-{index}",
            ReviewResult.EXISTING_INTENT,
            label="known",
            stratum=ReviewStratum.RANDOM_AUDIT,
        )
        for index in range(4)
    )
    decision = policy.decide(_evidence(window_reviews=audited))
    assert decision.action == RetrainAction.CALIBRATION_REQUEST
    assert decision.output["requires_held_out_calibration_gate"] is True


def test_frozen_policy_and_decisions_are_hash_verified_and_immutable(
    tmp_path: Path,
) -> None:
    path = _frozen_policy(tmp_path)
    envelope = load_frozen_retrain_policy(path)
    envelope["policy"]["selected"]["window_size"] = 999
    _write_json(path, envelope)
    with pytest.raises(RetrainProtocolError, match="hash is invalid"):
        load_frozen_retrain_policy(path)

    valid_path = _frozen_policy(tmp_path / "second")
    decision = FrozenRetrainPolicy(valid_path).decide(_evidence())
    store = RetrainDecisionStore(tmp_path / "decisions")
    artifact = store.save(decision)
    assert store.save(decision) == artifact
    changed = replace(decision, reason_codes=("CHANGED",))
    with pytest.raises(RetrainProtocolError, match="immutable"):
        store.save(changed)


def _calibration_evidence(
    root: Path,
    *,
    current_version: str = "threshold-v0",
    candidate_version: str = "threshold-v1",
    current_threshold: float = 0.9,
    candidate_threshold: float = 0.8,
) -> Path:
    root.mkdir(parents=True)
    _write_json(
        root / "manifest.json",
        {
            "evidence_version": "1.0",
            "champion_version": "v0",
            "current_threshold_version": current_version,
            "candidate_threshold_version": candidate_version,
            "current_threshold": current_threshold,
            "candidate_threshold": candidate_threshold,
            "candidate_selected_on_calibration_only": True,
            "selection_metric": "ood_f1",
            "future_intent_samples": 0,
        },
    )
    calibration = [
        {"sample_id": f"cal-known-{index}", "is_ood": False, "score": 0.1} for index in range(10)
    ] + [{"sample_id": f"cal-ood-{index}", "is_ood": True, "score": 0.8} for index in range(5)]
    evaluation = [
        {"sample_id": f"eval-known-{index}", "is_ood": False, "score": 0.1} for index in range(100)
    ] + [{"sample_id": f"eval-ood-{index}", "is_ood": True, "score": 0.8} for index in range(50)]
    _write_jsonl(root / "calibration_predictions.jsonl", calibration)
    _write_jsonl(root / "evaluation_predictions.jsonl", evaluation)
    return root


def test_calibration_candidate_is_gated_versioned_and_rollbackable(
    tmp_path: Path,
) -> None:
    policy_path = _frozen_policy(tmp_path)
    first_dir = _calibration_evidence(tmp_path / "calibration-1")
    first_evidence = CalibrationEvidence.load(first_dir)
    gate = FrozenCalibrationGate(policy_path)
    first_decision = gate.evaluate(first_dir)
    assert first_decision.accepted

    store = OODThresholdStore(tmp_path / "thresholds.json")
    store.promote(first_decision, first_evidence)
    second_dir = _calibration_evidence(
        tmp_path / "calibration-2",
        current_version="threshold-v1",
        candidate_version="threshold-v2",
        current_threshold=0.8,
        candidate_threshold=0.8,
    )
    second_evidence = CalibrationEvidence.load(second_dir)
    second_decision = gate.evaluate(second_dir)
    store.promote(second_decision, second_evidence)
    restored = store.rollback()
    assert restored["threshold_version"] == "threshold-v1"


def test_calibration_rejects_split_leakage(tmp_path: Path) -> None:
    evidence_dir = _calibration_evidence(tmp_path / "calibration")
    rows = (evidence_dir / "evaluation_predictions.jsonl").read_text(encoding="utf-8")
    rows = rows.replace("eval-known-0", "cal-known-0", 1)
    (evidence_dir / "evaluation_predictions.jsonl").write_text(rows, encoding="utf-8")
    with pytest.raises(RetrainProtocolError, match="splits overlap"):
        CalibrationEvidence.load(evidence_dir)


def test_explicit_retrain_state_machine_handles_rejected_candidate() -> None:
    machine = RetrainStateMachine()
    machine.transition(RetrainWorkflowState.REVIEW_REQUIRED)
    machine.transition(RetrainWorkflowState.ACCUMULATING)
    machine.transition(RetrainWorkflowState.RETRAIN_REQUESTED)
    machine.transition(RetrainWorkflowState.TRAINING)
    machine.transition(RetrainWorkflowState.CANDIDATE_READY)
    machine.transition(RetrainWorkflowState.PROMOTION_GATE)
    assert machine.transition(RetrainWorkflowState.ACCUMULATING) == "ACCUMULATING"


def test_performance_degradation_uses_independent_random_audit_bootstrap() -> None:
    baseline = [
        KnownAuditPrediction(f"base-{label}-{index}", label, label, 0.1)
        for label in ("a", "b")
        for index in range(10)
    ]
    recent = [
        KnownAuditPrediction(
            f"recent-{label}-{index}",
            label,
            label if label == "a" else "a",
            0.1,
        )
        for label in ("a", "b")
        for index in range(10)
    ]
    estimate = independent_audit_macro_f1_delta(baseline, recent, labels=["a", "b"], resamples=200)
    assert estimate.baseline_macro_f1 == 1.0
    assert estimate.recent_macro_f1 < 1.0
    assert estimate.lower < 0.0


def test_orchestrator_requires_retrain_request_and_resets_active_baseline(
    tmp_path: Path,
) -> None:
    policy = FrozenRetrainPolicy(_frozen_policy(tmp_path))
    reviews = tuple(
        _review(f"{label}-{index}", ReviewResult.NEW_INTENT, label=label)
        for label in ("new-a", "new-b")
        for index in range(5)
    )
    decision = policy.decide(_evidence(reviews))
    input_dir = tmp_path / "training-input"
    input_dir.mkdir()
    for name in ("train.jsonl", "validation.jsonl", "replay.jsonl"):
        (input_dir / name).write_text(
            '{"sample_id":"x","text":"x","label":"x"}\n', encoding="utf-8"
        )
    _write_json(
        input_dir / "label_schema.json",
        {"schema_version": "schema-v0", "intents": [{"name": "x"}]},
    )
    _write_json(
        input_dir / "parent_model.json",
        {
            "base_model": "Qwen/Qwen3-4B-Instruct-2507",
            "model_version": "v0",
            "data_version": "data-v0-next",
            "replay_version": "replay-v1",
        },
    )
    (input_dir / "training_config.yaml").write_text("strategy: qlora\n", encoding="utf-8")
    repository = SQLiteRepository(tmp_path / "app.db")
    repository.initialize()
    baseline_store = MonitoringBaselineStore(tmp_path / "baselines.json")
    orchestrator = RetrainingOrchestrator(
        repository=repository,
        trainer=FakeTrainingBackend(),
        quality_gate=QualityGate(0.02, 0.80, 0.01),
        registry=LocalModelRegistry(tmp_path / "registry.json"),
        deployment=DeploymentManager(tmp_path / "deployment.json"),
        monitoring_baseline_store=baseline_store,
        require_retrain_decision=True,
    )
    with pytest.raises(ValueError, match="requires a frozen-policy"):
        orchestrator.execute(input_dir, tmp_path / "blocked-output")

    outcome = orchestrator.execute(
        input_dir,
        tmp_path / "output",
        retrain_decision=decision,
    )
    job = repository.get_retrain_job(outcome.job_id)
    assert outcome.status == "DEPLOYED"
    assert job is not None
    assert job["retrain_decision_id"] == decision.decision_id
    assert job["retrain_policy_sha256"] == decision.policy_sha256
    assert job["retrain_payload_sha256"] == decision.retrain_payload_sha256
    assert baseline_store.state()["pending_champion_version"] == "1"
    assert (tmp_path / "output" / "retrain_decision.json").is_file()


def test_promotion_keeps_unserved_labels_and_original_provenance(tmp_path: Path) -> None:
    store = NewIntentAccumulatorStore(tmp_path / "accumulator.json")
    learned = _review("a", ReviewResult.NEW_INTENT, label="new-a")
    pending = _review("b", ReviewResult.NEW_INTENT, label="new-b")
    for record in (learned, pending):
        store.add(record, reviewed_at="2026-09-01", window_sequence=2)
    store.rollover_after_promotion(
        new_champion_version="v1", promoted_at="2026-09-02",
        supported_intents={"new-a"},
    )
    assert store.records() == (pending,)
    assert store.age_windows(current_window_sequence=7) == {"new-b": 5}
    assert not store.add(pending, reviewed_at="2026-09-03", window_sequence=7)
    with pytest.raises(RetrainProtocolError):
        store.add(replace(pending, sample_id="stale"), reviewed_at="2026-09-03")
    store.add(replace(pending, sample_id="c", source_model_version="v1"),
              reviewed_at="2026-09-03", window_sequence=7)
    before = store.snapshot()
    store.rollover_after_promotion(
        new_champion_version="v1", promoted_at="2026-09-03",
        supported_intents={"new-a"},
    )
    assert store.snapshot() == before
    assert store.counts() == {"new-b": 2}
    assert before["history"][0]["intents"]["new-b"]["samples"]["b"]["review"] == pending.to_dict()
    evidence = replace(_evidence(), champion_version="v1", window_reviews=(),
                       new_intent_reviews=store.records(), new_intent_age_windows={"new-b": 5})
    assert evidence.samples_per_new_intent == {"new-b": 2}
    with pytest.raises(RetrainProtocolError, match="mixes champion"):
        replace(evidence, window_reviews=(pending,))
