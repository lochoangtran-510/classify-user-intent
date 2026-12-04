"""End-to-end integration test for Steps 2 -> 3 -> 4 -> 5 -> 6 -> 7 continual lifecycle."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.deployment.live_promoter import ActiveServingPointer
from intent_mlops.domain import PredictionEvent, PredictionResult
from intent_mlops.orchestration.live_lifecycle import run_continual_lifecycle_tick
from intent_mlops.registry.local import LocalModelRegistry
from intent_mlops.retraining.live_monitor import (
    LiveMonitoringPipeline,
    default_live_retrain_policy,
)
from intent_mlops.retraining.policy import FrozenRetrainPolicy


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_end_to_end_continual_lifecycle_tick_promotes_new_champion(tmp_path):
    repo = SQLiteRepository(tmp_path / "app.db")
    repo.initialize()
    champion = "candidate-auto-807e6fe469bb45b3"
    schema = "schema-auto-807e6fe469bb45b3"
    base = datetime(2026, 11, 5, 9, 0, tzinfo=UTC)

    # Seed 20 prediction events (2 windows of 10) with 10 reviewed NEW_INTENT rows (5 each of 2 intents).
    for i in range(20):
        eid = f"evt-e2e-{i:04d}"
        ts = (base + timedelta(seconds=i)).isoformat()
        is_ood = i < 10
        repo.save_prediction(
            PredictionEvent(
                event_id=eid,
                timestamp=ts,
                text=f"e2e query {i}",
                prediction=PredictionResult(
                    predicted_domain="banking",
                    predicted_intent="oos" if is_ood else "balance",
                    confidence=0.2 if is_ood else 0.95,
                    probabilities={"balance": 0.2 if is_ood else 0.95},
                    model_version=champion,
                    schema_version=schema,
                ),
                ood_score=0.4 if is_ood else 0.03,
                is_ood=is_ood,
            ),
            review_reason="OOD_DETECTED" if is_ood else None,
        )
        if is_ood:
            label = "new_clinc_a" if i < 5 else "new_clinc_b"
            assert repo.complete_review(eid, label, ts, review_result="NEW_INTENT")

    replay_path = tmp_path / "replay-pool.jsonl"
    _write_jsonl(replay_path, [{"sample_id": f"r-{i}", "text": f"balance {i}", "label": "balance"} for i in range(10)])
    val_path = tmp_path / "validation_pool.jsonl"
    _write_jsonl(
        val_path,
        [
            *[{"sample_id": f"vb-{i}", "text": f"val bal {i}", "label": "balance"} for i in range(4)],
            *[{"sample_id": f"va-{i}", "text": f"val a {i}", "label": "new_clinc_a"} for i in range(4)],
            *[{"sample_id": f"vc-{i}", "text": f"val b {i}", "label": "new_clinc_b"} for i in range(4)],
        ],
    )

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
    work = tmp_path / "airflow-work"
    monitor = LiveMonitoringPipeline(repo, work / "monitor", champion_version=champion, schema_version=schema, policy=policy)
    registry = LocalModelRegistry(tmp_path / "registry.json")
    pointer_path = tmp_path / "models/active-serving.json"

    kwargs = {
        "repository": repo,
        "work_dir": work,
        "champion_version": champion,
        "schema_version": schema,
        "champion_schema": {"intents": ["balance"], "oos_label": "oos", "schema_version": schema},
        "parent_model": {"model_version": champion, "base_model": "Qwen/Qwen3-4B-Instruct-2507"},
        "replay_pool_path": replay_path,
        "validation_pool_path": val_path,
        "training_policy": {"initialization": "champion_adapter", "epochs": 2, "lr": 1e-4},
        "kaggle_owner": "lumaop",
        "parent_bundle": tmp_path / "parent",
        "parent_kernel": "lumaop/parent-v6",
        "detector_bundle": tmp_path / "detector",
        "detector_kernel": "lumaop/detector-v6",
        "registry": registry,
        "serving_pointer_path": pointer_path,
        "mode": "mock",
        "monitor": monitor,
        "min_train_per_new_intent": 5,
        "min_total_new_train": 10,
        "min_validation_per_new_intent": 4,
        "replay_per_old_intent": 5,
    }

    # Tick 1: Monitoring -> RETRAIN_REQUEST -> Snapshot built -> Kaggle mock TRAINING
    t1 = run_continual_lifecycle_tick(**kwargs)
    assert t1["status"] == "TRAINING"
    # Tick 2: Kaggle mock EVALUATING
    t2 = run_continual_lifecycle_tick(**kwargs)
    assert t2["status"] == "EVALUATING"
    # Tick 3: Kaggle mock DECISION_READY -> Registry + Modal promotion -> atomic active-serving.json!
    t3 = run_continual_lifecycle_tick(**kwargs)
    assert t3["status"] == "PROMOTED"
    ptr = ActiveServingPointer(pointer_path).read()
    assert ptr is not None and ptr["model_version"].startswith("candidate-cycle-")
    assert registry.get_alias("champion") is not None
