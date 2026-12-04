"""Tests for Step 3: Champion parent verification & live Snapshot Builder from Luma SQLite."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import PredictionEvent, PredictionResult
from intent_mlops.training.contracts import ContractError
from intent_mlops.training.live_snapshot import (
    build_live_snapshot_from_db,
    verify_champion_parent_dir,
)
from intent_mlops.training.snapshot import SnapshotConfig


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _seed_reviewed_new_intent(
    repo: SQLiteRepository,
    *,
    label: str,
    count: int,
    model_version: str,
    start_idx: int = 0,
) -> None:
    base = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
    for i in range(count):
        eid = f"evt-{label}-{start_idx + i:04d}"
        ts = (base + timedelta(seconds=start_idx + i)).isoformat()
        event = PredictionEvent(
            event_id=eid,
            timestamp=ts,
            text=f"utterance for {label} sample {i}",
            prediction=PredictionResult(
                predicted_domain="discovered",
                predicted_intent="oos",
                confidence=0.2,
                probabilities={"balance": 0.2},
                model_version=model_version,
                schema_version="schema-v6",
            ),
            ood_score=0.45,
            is_ood=True,
            review_status="PENDING",
        )
        repo.save_prediction(event, review_reason="OOD_DETECTED")
        assert repo.complete_review(eid, label, ts, review_result="NEW_INTENT")


def test_verify_champion_parent_dir(tmp_path):
    parent = tmp_path / "champion"
    (parent / "adapter").mkdir(parents=True)
    (parent / "adapter/adapter_config.json").write_text("{}")
    (parent / "adapter/adapter_model.safetensors").write_bytes(b"weights")
    (parent / "prototype_detector.safetensors").write_bytes(b"proto")
    (parent / "threshold.json").write_text('{"threshold": 0.120858}')
    _write_jsonl(parent / "replay-pool.jsonl", [{"sample_id": "r1", "text": "hi", "label": "balance"}])

    info = verify_champion_parent_dir(parent)
    assert info["replay_row_count"] == 1
    assert info["replay_intent_count"] == 1

    (parent / "threshold.json").unlink()
    with pytest.raises(ContractError):
        verify_champion_parent_dir(parent)


def test_build_live_snapshot_supports_clinc_and_custom_intents_with_lineage(tmp_path):
    repo = SQLiteRepository(tmp_path / "app.db")
    repo.initialize()
    champion_version = "candidate-auto-807e6fe469bb45b3"

    # 1) CLINC150 new intent (has standard validation pool) -> 6 reviewed rows
    _seed_reviewed_new_intent(repo, label="clinc_new_1", count=6, model_version=champion_version, start_idx=0)
    # 2) Custom intent outside CLINC150 -> needs train(5) + val(4) + test(3) = 12 reviewed rows
    _seed_reviewed_new_intent(repo, label="custom_crypto_wallet", count=12, model_version=champion_version, start_idx=100)

    replay_path = tmp_path / "replay-pool.jsonl"
    _write_jsonl(
        replay_path,
        [{"sample_id": f"old-{i}", "text": f"check balance {i}", "label": "balance"} for i in range(10)],
    )
    val_path = tmp_path / "validation_pool.jsonl"
    _write_jsonl(
        val_path,
        [
            *[{"sample_id": f"val-old-{i}", "text": f"val balance {i}", "label": "balance"} for i in range(4)],
            *[{"sample_id": f"val-new-{i}", "text": f"val clinc {i}", "label": "clinc_new_1"} for i in range(4)],
        ],
    )

    out_dir = tmp_path / "snapshot-out"
    result = build_live_snapshot_from_db(
        repository=repo,
        output_dir=out_dir,
        champion_version=champion_version,
        champion_schema={"intents": ["balance"], "oos_label": "oos", "schema_version": "schema-v6"},
        parent_model={"model_version": champion_version, "base_model": "Qwen/Qwen3-4B-Instruct-2507"},
        replay_pool_path=replay_path,
        validation_pool_path=val_path,
        training_policy={"initialization": "champion_adapter", "epochs": 2, "lr": 1e-4},
        config=SnapshotConfig(
            candidate_version="candidate-live-001",
            data_version="data-live-001",
            schema_version="schema-live-001",
            min_train_samples_per_new_intent=5,
            min_total_new_train_samples=10,
            replay_per_old_intent=5,
            replay_oos_samples=0,
            min_validation_samples_per_new_intent=4,
            seed=42,
        ),
        min_custom_test_per_intent=3,
    )

    assert result["clinc_intents"] == ["clinc_new_1"]
    assert result["custom_intents"] == ["custom_crypto_wallet"]
    assert result["custom_test_count"] == 3
    assert (out_dir / "promotion_data_manifest.json").exists()
    assert (out_dir / "custom_test.jsonl").exists()

    # Verify lineage was recorded in SQLite dataset_snapshots & dataset_membership!
    with repo._connect() as c:
        snap_count = c.execute("SELECT COUNT(*) FROM dataset_snapshots").fetchone()[0]
        linked_train = c.execute(
            "SELECT COUNT(*) FROM dataset_membership WHERE split = 'train' AND event_id IS NOT NULL"
        ).fetchone()[0]
    assert snap_count == 1
    assert linked_train == 11  # 6 clinc_new_1 + 5 custom_crypto_wallet train rows
