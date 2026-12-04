"""Tests for Step 4: generalized Kaggle Train + Paired Eval + G1-G5 Coordinator."""
from __future__ import annotations

import json
from pathlib import Path

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.orchestration.kaggle_coordinator import (
    KaggleCycleConfig,
    KaggleCycleCoordinator,
)


def _make_config(tmp_path: Path, *, mode: str = "mock", mock_accept: bool = True, max_jobs: int = 1) -> KaggleCycleConfig:
    snap = tmp_path / "snapshot"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "promotion_data_manifest.json").write_text(
        json.dumps(
            {
                "candidate_version": "candidate-live-007",
                "data_version": "data-live-007",
                "schema_version": "schema-live-007",
                "champion_version": "candidate-auto-807e6fe469bb45b3",
            }
        ),
        encoding="utf-8",
    )
    return KaggleCycleConfig(
        cycle_id="cycle-007",
        kaggle_owner="customuser",
        snapshot_dir=snap,
        parent_bundle=tmp_path / "parent",
        parent_kernel="customuser/parent-v6",
        detector_bundle=tmp_path / "detector",
        detector_kernel="customuser/detector-v6",
        mode=mode,  # type: ignore[arg-type]
        max_training_jobs=max_jobs,
        mock_accept=mock_accept,
    )


def test_coordinator_mock_lifecycle_accept_and_sqlite_sync(tmp_path):
    repo = SQLiteRepository(tmp_path / "app.db")
    repo.initialize()
    coord = KaggleCycleCoordinator(tmp_path / "work", _make_config(tmp_path, mode="mock", mock_accept=True), repository=repo)

    s1 = coord.tick()
    assert s1["phase"] == "TRAINING"
    assert s1["training_ref"] == "customuser/qwen3-train-cycle-007"
    assert s1["training_jobs_submitted"] == 1
    assert repo.get_retrain_job("cycle-007")["status"] == "TRAINING"

    s2 = coord.tick()
    assert s2["phase"] == "EVALUATING"

    s3 = coord.tick()
    assert s3["phase"] == "DECISION_READY"
    assert s3["decision"]["accepted"] is True
    assert repo.get_retrain_job("cycle-007")["status"] == "DECISION_READY"


def test_coordinator_mock_rejection_marks_rejected(tmp_path):
    repo = SQLiteRepository(tmp_path / "app.db")
    repo.initialize()
    coord = KaggleCycleCoordinator(tmp_path / "work", _make_config(tmp_path, mode="mock", mock_accept=False), repository=repo)

    coord.tick()  # TRAINING
    coord.tick()  # EVALUATING
    final = coord.tick()  # REJECTED
    assert final["phase"] == "REJECTED"
    assert final["decision"]["accepted"] is False
    assert "G4_ood_auroc" in final["decision"]["failed_gates"]
    assert repo.get_retrain_job("cycle-007")["status"] == "REJECTED"


def test_coordinator_dry_run_never_submits_and_quota_cap_enforced(tmp_path):
    called = []
    coord = KaggleCycleCoordinator(
        tmp_path / "work",
        _make_config(tmp_path, mode="dry_run"),
        kaggle_cli=lambda args: called.append(args) or "",
    )
    state = coord.tick()
    assert state["phase"] == "SNAPSHOT_READY"
    assert state["dry_run_planned_push"] == "customuser/qwen3-train-cycle-007"
    assert called == []

    # Simulate exhausted quota
    state["training_jobs_submitted"] = 1
    coord._save_state(state)
    capped = coord.tick()
    assert capped["phase"] == "BUDGET_EXHAUSTED"
    assert called == []
