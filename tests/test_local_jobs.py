"""Crash/retry tests for the core CPU orchestration jobs invoked by Airflow."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from intent_mlops.bootstrap import build_container
from intent_mlops.config import PROJECT_ROOT
from intent_mlops.ops.storage import atomic_json, backup_database, sha256
from intent_mlops.orchestration.local_jobs import (
    backup_restore_check,
    job_lock,
    lifecycle_mock,
    prepare_run,
    registry_rollback_drill,
    review_backlog_audit,
)


def _prepare_mock_workspace(workspace: Path) -> Path:
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/ci_mock.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = {key: str(workspace / "demo" / key) for key in cfg["paths"]}
    cfg["paths"]["database"] = str(workspace / "demo/app.db")
    cfg_path = workspace / "demo-config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    container = build_container(cfg_path)
    event = container.prediction_service.predict("Check my flight status")
    with container.repository._connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO review_queue (id,event_id,reason,created_at) VALUES ('rev-1',?,'fixture',?)",
            (event.event_id, event.timestamp),
        )
    release = {
        "schema": "intent-mlops-release-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "model_version": container.settings.model.version,
        "schema_version": container.settings.model.schema_version,
        "runtime": container.settings.model.backend,
    }
    snapshot = workspace / "snapshots/demo.db"
    backup_database(container.repository.database_path, snapshot, release)
    metrics = {
        "macro_f1": 0.91,
        "old_intent_f1": 0.92,
        "new_intent_f1": 0.86,
        "harmonic_f1": 0.889,
        "ood_auroc": 0.93,
        "ood_fpr95": 0.11,
        "forgetting": 0.018,
        "training_time_sec": 0.0,
    }
    manifest = {
        "schema": "luma-jobs-v1",
        "mode": "mock",
        "remote_jobs_enabled": False,
        "snapshot": "snapshots/demo.db",
        "snapshot_sha256": sha256(snapshot),
        "snapshot_created_at": datetime.now(UTC).isoformat(),
        "release": release,
        "fixture_metrics": metrics,
        "rules_version": "review-lineage-v1",
        "policy": {"max_old_f1_drop": 0.02, "min_new_f1": 0.80, "max_overall_f1_drop": 0.01},
    }
    atomic_json(workspace / "inputs.json", manifest)
    return workspace


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return _prepare_mock_workspace(tmp_path / "jobs")


def test_cpu_jobs_are_pinned_and_repeatable_without_source_writes(workspace: Path) -> None:
    snapshot = workspace / "snapshots/demo.db"
    before = sha256(snapshot)
    context = prepare_run(workspace, "run-1")
    assert review_backlog_audit(context) == review_backlog_audit(context)
    assert backup_restore_check(context)["backup"] == backup_restore_check(context)["backup"]
    assert lifecycle_mock(context) == lifecycle_mock(context)
    assert registry_rollback_drill(context) == registry_rollback_drill(context)
    report = json.loads(Path(registry_rollback_drill(context)["artifact"]).read_text())
    assert report["registered_versions"] == 2 and report["champion_after_rollback"] == "1"
    assert sha256(snapshot) == before
    # Retry must use the first committed input, even if the intake manifest is replaced.
    (workspace / "inputs.json").write_text("{}")
    assert prepare_run(workspace, "run-1") == context


@pytest.mark.parametrize("phase", ["train", "eval"])
def test_lost_mock_submit_response_reconciles_reference_after_restart(
    workspace: Path, phase: str
) -> None:
    context = prepare_run(workspace, "lost-" + phase)
    with pytest.raises(RuntimeError, match="lost mock"):
        lifecycle_mock(context, fault=phase + "_lost_response")
    lifecycle_mock(context)
    jobs = list((Path(context["directory"]) / "fake-jobs").glob("*.json"))
    assert len(jobs) == 2
    assert {json.loads(job.read_text())["phase"] for job in jobs} == {"train", "eval"}


def test_unknown_submit_is_attention_not_another_dispatch(workspace: Path) -> None:
    context = prepare_run(workspace, "before-dispatch")
    with pytest.raises(RuntimeError, match="before dispatch"):
        lifecycle_mock(context, fault="before_train_dispatch")
    with pytest.raises(RuntimeError, match="NEEDS_ATTENTION"):
        lifecycle_mock(context)
    state = json.loads((Path(context["directory"]) / "cycle.json").read_text())
    assert state["reason"] == "TRAINING_SUBMISSION_UNCERTAIN"
    assert not list((Path(context["directory"]) / "fake-jobs").glob("*.json"))


def test_missing_or_modified_artifact_blocks_run(workspace: Path) -> None:
    context = prepare_run(workspace, "missing")
    lifecycle_mock(context)
    snapshot = workspace / "snapshots/demo.db"
    snapshot.write_bytes(snapshot.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="snapshot"):
        lifecycle_mock(context)


def test_one_owner_per_cycle_and_crash_after_promotion(workspace: Path) -> None:
    context = prepare_run(workspace, "cycle-lock")
    directory = Path(context["directory"])
    with job_lock(directory / "cycle.lock"), pytest.raises(RuntimeError, match="another coordinator"):
        lifecycle_mock(context)
    lifecycle_mock(context)
    with pytest.raises(RuntimeError, match="after mock promotion"):
        registry_rollback_drill(context, fault="after_promote")
    report = json.loads(Path(registry_rollback_drill(context)["artifact"]).read_text())
    assert report["registered_versions"] == 2 and report["champion_after_rollback"] == "1"


def _killed_worker(context: dict, phase: str) -> None:
    import os
    import signal

    def checkpoint(current, path):
        if current == phase:
            atomic_json(
                path.parent.parent / "kill-evidence.json",
                {"job": str(path), "sha256": sha256(path)},
            )
            os.kill(os.getpid(), signal.SIGKILL)

    lifecycle_mock(context, checkpoint=checkpoint)


@pytest.mark.parametrize("phase", ["train", "eval"])
def test_sigkill_releases_lock_and_reconciles_without_duplicate_jobs(
    workspace: Path, phase: str
) -> None:
    import multiprocessing
    import signal

    context = prepare_run(workspace, "sigkill-" + phase)
    process = multiprocessing.get_context("spawn").Process(
        target=_killed_worker, args=(context, phase)
    )
    process.start()
    process.join(timeout=15)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Worker did not reach kill checkpoint")
    assert process.exitcode == -signal.SIGKILL
    directory = Path(context["directory"])
    evidence = json.loads((directory / "kill-evidence.json").read_text())
    assert sha256(evidence["job"]) == evidence["sha256"]
    lifecycle_mock(context)
    jobs = list((directory / "fake-jobs").glob("*.json"))
    assert len(jobs) == 2
