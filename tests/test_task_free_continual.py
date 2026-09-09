from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from intent_mlops.data.confirmed import materialize_confirmed_training_rows
from intent_mlops.retraining.evidence import (
    RetrainEvidence,
    RetrainProtocolError,
    ReviewRecord,
    ReviewResult,
    ReviewStratum,
    estimate_unsupported_traffic,
)
from intent_mlops.retraining.policy import FrozenRetrainPolicy, RetrainAction
from intent_mlops.retraining.simulation import (
    ArrivalPattern,
    EpisodeSpec,
    FrequencyShape,
    generate_episode,
)
from intent_mlops.training.contracts import TrainingInputContract
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot


def _review(
    index: int,
    result: ReviewResult,
    *,
    stratum: ReviewStratum = ReviewStratum.RANDOM_AUDIT,
    label: str | None = None,
) -> ReviewRecord:
    return ReviewRecord(
        sample_id=f"sample-{index}",
        stratum=stratum,
        result=result,
        source_model_version="champion-v0",
        predicted_label="known" if result == ReviewResult.EXISTING_INTENT else "oos",
        resolved_label=label,
        inclusion_probability=0.1 if stratum == ReviewStratum.RANDOM_AUDIT else None,
    )


def _policy() -> FrozenRetrainPolicy:
    draft = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/retrain_policy_stage1.yaml").read_text(
            encoding="utf-8"
        )
    )
    selected = {name: values[0] for name, values in draft["sensitivity"].items()}
    selected.update(
        {
            "window_size": 250,
            "min_train_samples_per_new_intent": 5,
            "min_total_new_train_samples": 5,
            "unsupported_traffic_threshold": 0.05,
            "max_ready_wait_windows": 4,
            "min_requests_since_last_retrain": 500,
            "cooldown_windows": 1,
        }
    )
    draft["traffic_estimation"]["min_random_audit_reviews"] = 20
    policy = {
        "policy_schema_version": "2.0",
        "policy_id": "test-task-free",
        "status": "frozen",
        "scope": "task_free_stream",
        "frozen_at": "test",
        "source_sensitivity_sha256": "test",
        "selected": selected,
        "monitoring": draft["monitoring"],
        "review": draft["review"],
        "traffic_estimation": draft["traffic_estimation"],
        "performance": draft["performance"],
        "recalibration_trigger": draft["recalibration_trigger"],
        "calibration_gate": draft["calibration_gate"],
        "data_gate": draft["data_gate"],
    }
    return FrozenRetrainPolicy.from_policy(policy)


def _evidence(
    *,
    window_reviews: tuple[ReviewRecord, ...],
    new_reviews: tuple[ReviewRecord, ...],
    age: int = 0,
    budget: bool = True,
) -> RetrainEvidence:
    labels = {str(row.resolved_label) for row in new_reviews}
    return RetrainEvidence(
        evidence_version="2.0",
        champion_version="champion-v0",
        dataset_version="data-v0",
        schema_version="schema-v0",
        window_id="window-10",
        request_count=250,
        suspicious_request_count=60,
        oos_rate=0.24,
        low_conf_rate=0.24,
        consecutive_alert_windows=2,
        window_reviews=window_reviews,
        new_intent_reviews=new_reviews,
        new_intent_age_windows={label: age for label in labels},
        requests_since_last_retrain=1_000,
        windows_since_last_retrain=4,
        training_policy_sha256="training-policy",
        monitoring_baseline_sha256="baseline",
        training_budget_available=budget,
    )


def test_retrain_evidence_rejects_task_boundary_fields() -> None:
    value = _evidence(window_reviews=(), new_reviews=()).to_dict()
    value["transition"] = "stage1"
    with pytest.raises(RetrainProtocolError, match="leaked"):
        RetrainEvidence.from_dict(value)


def test_unsupported_traffic_uses_random_audit_only() -> None:
    audit = tuple(
        _review(
            index,
            ReviewResult.NEW_INTENT if index < 5 else ReviewResult.EXISTING_INTENT,
            label="new-a" if index < 5 else "known",
        )
        for index in range(20)
    )
    estimate = estimate_unsupported_traffic(audit)
    assert estimate is not None
    assert estimate.point == pytest.approx(0.25)
    discovery = _review(
        99,
        ReviewResult.NEW_INTENT,
        stratum=ReviewStratum.DISCOVERY,
        label="new-a",
    )
    with pytest.raises(RetrainProtocolError, match="random audit only"):
        estimate_unsupported_traffic((*audit, discovery))


def test_one_high_impact_intent_can_trigger_without_waiting_for_twenty() -> None:
    audits = tuple(
        _review(
            index,
            ReviewResult.NEW_INTENT if index < 10 else ReviewResult.EXISTING_INTENT,
            label="new-a" if index < 10 else "known",
        )
        for index in range(20)
    )
    novelty = tuple(
        _review(
            100 + index,
            ReviewResult.NEW_INTENT,
            stratum=ReviewStratum.DISCOVERY,
            label="new-a",
        )
        for index in range(5)
    )
    decision = _policy().decide(_evidence(window_reviews=audits, new_reviews=novelty))
    assert decision.action == RetrainAction.RETRAIN_REQUEST
    assert decision.output["selected_new_intents"] == ["new-a"]
    assert decision.conditions["traffic_impact"]


def test_max_wait_triggers_rare_ready_intent_and_budget_blocks_launch() -> None:
    novelty = tuple(
        _review(
            100 + index,
            ReviewResult.NEW_INTENT,
            stratum=ReviewStratum.DISCOVERY,
            label="rare-intent",
        )
        for index in range(5)
    )
    evidence = _evidence(window_reviews=(), new_reviews=novelty, age=4)
    decision = _policy().decide(evidence)
    assert decision.action == RetrainAction.RETRAIN_REQUEST
    assert decision.conditions["max_wait_reached"]
    blocked = _policy().decide(
        _evidence(window_reviews=(), new_reviews=novelty, age=4, budget=False)
    )
    assert blocked.action == RetrainAction.ACCUMULATE_ONLY
    assert "TRAINING_BUDGET_UNAVAILABLE" in blocked.reason_codes


def test_episode_generator_supports_hidden_long_tail_bursts() -> None:
    events = generate_episode(
        EpisodeSpec(
            episode_id="episode",
            active_new_intents=5,
            new_traffic_mass=0.20,
            arrival=ArrivalPattern.BURSTY,
            frequency=FrequencyShape.LONG_TAIL,
            request_count=1_000,
            seed=7,
        )
    )
    labels = [row.resolved_label for row in events if row.result == ReviewResult.NEW_INTENT]
    counts = {label: labels.count(label) for label in set(labels)}
    assert len(counts) >= 3
    assert max(counts.values()) > min(counts.values())
    assert not hasattr(events[0], "stage")


def test_snapshot_unlocks_only_ready_validation_and_supports_new_only(tmp_path: Path) -> None:
    champion_schema = {
        "schema_version": "v0",
        "oos_label": "oos",
        "intents": [{"id": 0, "name": "old-a"}, {"id": 1, "name": "old-b"}],
    }
    parent = {"model_version": "champion-v0", "base_model": "Qwen/Qwen3-4B"}
    new_rows = [
        {"sample_id": f"new-a-{index}", "text": "x", "label": "new-a"} for index in range(5)
    ] + [{"sample_id": f"new-b-{index}", "text": "x", "label": "new-b"} for index in range(2)]
    old_rows = [
        {"sample_id": f"{label}-{index}", "text": "x", "label": label}
        for label in ("old-a", "old-b")
        for index in range(3)
    ]
    validation = [
        {"sample_id": f"val-{label}-{index}", "text": "x", "label": label}
        for label in ("old-a", "old-b", "new-a", "new-b")
        for index in range(2)
    ]
    policy = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/training_policy_stage1.yaml").read_text(
            encoding="utf-8"
        )
    )
    manifest = build_continual_training_snapshot(
        output_dir=tmp_path,
        champion_schema=champion_schema,
        parent_model=parent,
        confirmed_new_rows=new_rows,
        old_training_rows=old_rows,
        validation_pool=validation,
        training_policy=policy,
        config=SnapshotConfig(
            candidate_version="candidate-v1",
            data_version="data-v1",
            schema_version="schema-v1",
            min_train_samples_per_new_intent=5,
            min_total_new_train_samples=5,
            replay_per_old_intent=0,
            replay_oos_samples=0,
            min_validation_samples_per_new_intent=2,
        ),
    )
    assert manifest["new_intents"] == ["new-a"]
    assert manifest["replay_sample_count"] == 0
    validation_rows = [
        json.loads(line)
        for line in (tmp_path / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {row["label"] for row in validation_rows} == {"old-a", "old-b", "new-a"}
    TrainingInputContract().validate(tmp_path)


def test_confirmed_rows_join_public_text_without_hidden_ground_truth() -> None:
    audits = tuple(
        _review(
            index,
            ReviewResult.NEW_INTENT if index < 10 else ReviewResult.EXISTING_INTENT,
            label="new-a" if index < 10 else "known",
        )
        for index in range(20)
    )
    novelty = tuple(
        _review(
            100 + index,
            ReviewResult.NEW_INTENT,
            stratum=ReviewStratum.DISCOVERY,
            label="new-a",
        )
        for index in range(5)
    )
    decision = _policy().decide(_evidence(window_reviews=audits, new_reviews=novelty))
    reviews = [row.to_dict() for row in novelty]
    reviews.append(
        _review(
            999,
            ReviewResult.NEW_INTENT,
            stratum=ReviewStratum.DISCOVERY,
            label="new-b",
        ).to_dict()
    )
    public = [
        {"event_id": row["sample_id"], "timestamp": "t", "text": f"text {index}"}
        for index, row in enumerate(reviews)
    ]

    result = materialize_confirmed_training_rows(
        public_events=public,
        review_rows=reviews,
        retrain_decision=decision,
    )

    assert len(result.rows) == 5
    assert {row["label"] for row in result.rows} == {"new-a"}
    assert result.manifest["ignored_confirmed_intent_counts"] == {"new-b": 1}
    assert result.manifest["benchmark_ground_truth_used"] is False
    assert all(row["confirmed_by_review"] is True for row in result.rows)


def test_confirmed_rows_reject_public_label_leakage() -> None:
    audits = tuple(
        _review(
            index,
            ReviewResult.NEW_INTENT if index < 10 else ReviewResult.EXISTING_INTENT,
            label="new-a" if index < 10 else "known",
        )
        for index in range(20)
    )
    novelty = tuple(
        _review(
            100 + index,
            ReviewResult.NEW_INTENT,
            stratum=ReviewStratum.DISCOVERY,
            label="new-a",
        )
        for index in range(5)
    )
    decision = _policy().decide(_evidence(window_reviews=audits, new_reviews=novelty))
    with pytest.raises(RetrainProtocolError, match="leaks labels"):
        materialize_confirmed_training_rows(
            public_events=[
                {"event_id": row.sample_id, "text": "x", "true_label": "new-a"}
                for row in novelty
            ],
            review_rows=[row.to_dict() for row in novelty],
            retrain_decision=decision,
        )
