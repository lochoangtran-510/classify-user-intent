"""Crash/retry tests for the same CPU functions invoked by Airflow."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from intent_mlops.assistant.operations import sha256
from intent_mlops.orchestration.local_jobs import (
    backup_restore_check,
    job_lock,
    lifecycle_mock,
    prepare_run,
    registry_rollback_drill,
    review_backlog_audit,
)
from pipelines.luma_ops import prepare_demo


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "jobs"
    prepare_demo(root)
    return root


def test_cpu_jobs_are_pinned_and_repeatable_without_source_writes(workspace):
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
def test_lost_mock_submit_response_reconciles_reference_after_restart(workspace, phase):
    context = prepare_run(workspace, "lost-" + phase)
    with pytest.raises(RuntimeError, match="lost mock"):
        lifecycle_mock(context, fault=phase + "_lost_response")
    lifecycle_mock(context)
    jobs = list((Path(context["directory"]) / "fake-jobs").glob("*.json"))
    assert len(jobs) == 2
    assert {json.loads(job.read_text())["phase"] for job in jobs} == {"train", "eval"}


def test_unknown_submit_is_attention_not_another_dispatch(workspace):
    context = prepare_run(workspace, "before-dispatch")
    with pytest.raises(RuntimeError, match="before dispatch"):
        lifecycle_mock(context, fault="before_train_dispatch")
    with pytest.raises(RuntimeError, match="NEEDS_ATTENTION"):
        lifecycle_mock(context)
    state = json.loads((Path(context["directory"]) / "cycle.json").read_text())
    assert state["reason"] == "TRAINING_SUBMISSION_UNCERTAIN"
    assert not list((Path(context["directory"]) / "fake-jobs").glob("*.json"))


def test_missing_or_modified_artifact_blocks_run(workspace):
    context = prepare_run(workspace, "missing")
    lifecycle_mock(context)
    snapshot = workspace / "snapshots/demo.db"
    snapshot.write_bytes(snapshot.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="snapshot"):
        lifecycle_mock(context)


def test_one_owner_per_cycle_and_crash_after_promotion(workspace):
    context = prepare_run(workspace, "cycle-lock")
    directory = Path(context["directory"])
    with job_lock(directory / "cycle.lock"), pytest.raises(RuntimeError, match="another coordinator"):
        lifecycle_mock(context)
    lifecycle_mock(context)
    with pytest.raises(RuntimeError, match="after mock promotion"):
        registry_rollback_drill(context, fault="after_promote")
    report = json.loads(Path(registry_rollback_drill(context)["artifact"]).read_text())
    assert report["registered_versions"] == 2 and report["champion_after_rollback"] == "1"


def _killed_worker(context, phase):
    import os
    import signal

    from intent_mlops.assistant.operations import atomic_json

    def checkpoint(current, path):
        if current == phase:
            atomic_json(path.parent.parent / "kill-evidence.json", {"job": str(path), "sha256": sha256(path)})
            os.kill(os.getpid(), signal.SIGKILL)
    lifecycle_mock(context, checkpoint=checkpoint)


@pytest.mark.parametrize("phase", ["train", "eval"])
def test_sigkill_releases_lock_and_reconciles_without_duplicate_jobs(workspace, phase):
    import multiprocessing
    import signal

    context = prepare_run(workspace, "sigkill-" + phase)
    process = multiprocessing.get_context("spawn").Process(target=_killed_worker, args=(context, phase))
    process.start()
    process.join(timeout=15)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Worker did not reach kill checkpoint")
    assert process.exitcode == -signal.SIGKILL
    directory = Path(context["directory"])
    evidence = json.loads((directory / "kill-evidence.json").read_text())
    assert json.loads((directory / "cycle.json").read_text())["phase"] == ("TRAIN_SUBMITTING" if phase == "train" else "EVAL_SUBMITTING")
    assert lifecycle_mock(context)["phase"] == "DECISION_READY"
    assert sha256(evidence["job"]) == evidence["sha256"]
    assert len(list((directory / "fake-jobs").glob("*.json"))) == 2
    assert registry_rollback_drill(context) == registry_rollback_drill(context)
