"""Tests for Step 2: live sliding-window monitoring & RetrainPolicy over Luma SQLite."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import PredictionEvent, PredictionResult
from intent_mlops.retraining.live_monitor import (
    LiveMonitoringPipeline,
    default_live_retrain_policy,
)
from intent_mlops.retraining.policy import FrozenRetrainPolicy, RetrainAction


def _seed_events(
    repo: SQLiteRepository,
    count: int,
    *,
    model_version: str = "candidate-auto-807e6fe469bb45b3",
    schema_version: str = "schema-auto-807e6fe469bb45b3",
    ood_count: int = 0,
    start_index: int = 0,
) -> list[str]:
    base = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    ids: list[str] = []
    for i in range(count):
        idx = start_index + i
        is_ood = i < ood_count
        event_id = f"evt-{model_version[-4:]}-{idx:05d}"
        event = PredictionEvent(
            event_id=event_id,
            timestamp=(base + timedelta(seconds=idx)).isoformat(),
            text=f"user query {idx}",
            prediction=PredictionResult(
                predicted_domain="banking",
                predicted_intent="oos" if is_ood else "balance",
                confidence=0.25 if is_ood else 0.94,
                probabilities={"balance": 0.25 if is_ood else 0.94},
                model_version=model_version,
                schema_version=schema_version,
            ),
            ood_score=0.35 if is_ood else 0.04,
            is_ood=is_ood,
            review_status="PENDING",
        )
        repo.save_prediction(event, review_reason="OOD_DETECTED" if is_ood else None)
        ids.append(event_id)
    return ids


def test_live_monitor_cursor_non_overlapping_and_retrain_trigger(tmp_path):
    repo = SQLiteRepository(tmp_path / "app.db")
    repo.initialize()
    policy = FrozenRetrainPolicy.from_policy(
        default_live_retrain_policy(
            window_size=10,
            min_train_samples_per_new_intent=5,
            min_total_new_train_samples=10,
            cooldown_windows=1,
            min_requests_since_last_retrain=20,
            max_ready_wait_windows=1,
        )
    )
    pipeline = LiveMonitoringPipeline(
        repo,
        tmp_path / "monitor-state",
        champion_version="candidate-auto-807e6fe469bb45b3",
        schema_version="schema-auto-807e6fe469bb45b3",
        policy=policy,
    )

    # Fewer than window_size -> no window evaluated.
    _seed_events(repo, 9, start_index=0)
    assert pipeline.evaluate_next_window() is None

    # Complete Window 1 (10 events, 2 OOD) + review 10 NEW_INTENT samples (5 each of 2 intents).
    _seed_events(repo, 11, ood_count=10, start_index=9)
    # Also insert an event from an old champion version — must be ignored by cursor.
    _seed_events(repo, 5, model_version="old-v5", start_index=100)

    # Mark 5 reviews as new_intent_a and 5 as new_intent_b.
    reviews = repo.list_reviews(limit=50)
    reviewed_at = datetime(2026, 11, 1, 12, 30, tzinfo=UTC).isoformat()
    for idx, row in enumerate(reviews[:10]):
        label = "new_intent_a" if idx < 5 else "new_intent_b"
        assert repo.complete_review(row["event_id"], label, reviewed_at, review_result="NEW_INTENT")

    step1 = pipeline.evaluate_next_window()
    assert step1 is not None
    assert step1.window_sequence == 1
    assert step1.accumulated_new_intents == {"new_intent_a": 5, "new_intent_b": 5}
    # Window 1 only has 10 requests (< min_requests_since_last_retrain=20) and age=0 -> not yet RETRAIN_REQUEST.
    assert step1.decision.action != RetrainAction.RETRAIN_REQUEST
    assert step1.decision_path.exists()

    # Window 2 completes (total 20 requests, age of new intents is now 1 == max_ready_wait_windows) -> RETRAIN_REQUEST!
    step2 = pipeline.evaluate_next_window()
    assert step2 is not None
    assert step2.window_sequence == 2
    assert step2.decision.action == RetrainAction.RETRAIN_REQUEST
    assert step2.decision.output["selected_new_intents"] == ["new_intent_a", "new_intent_b"]

    # Cursor is exhausted — calling again returns None (non-overlapping).
    assert pipeline.evaluate_next_window() is None

    # Recording a failed payload blocks duplicate retrain on the next window.
    pipeline.record_retrain_outcome(
        promoted=False,
        payload_sha256=step2.decision.retrain_payload_sha256,
    )
    _seed_events(repo, 10, start_index=200)
    step3 = pipeline.evaluate_next_window()
    assert step3 is not None
    assert step3.decision.action == RetrainAction.ACCUMULATE_ONLY
    assert "UNCHANGED_FAILED_EVIDENCE" in step3.decision.reason_codes
