"""Manual-only CPU DAGs; no provider clients, weights, or production database mounts."""
import os
import signal
from datetime import UTC, datetime, timedelta

try:
    from airflow.sdk import dag, get_current_context, task
except ImportError:  # Retain the separately recorded Airflow 2 local rehearsal.
    from airflow.decorators import dag, task
    from airflow.operators.python import get_current_context

from intent_mlops.assistant.operations import atomic_json, sha256
from intent_mlops.orchestration.local_jobs import (
    backup_restore_check,
    lifecycle_mock,
    prepare_run,
    registry_rollback_drill,
    review_backlog_audit,
)


@task(retries=2, retry_delay=timedelta(seconds=10), execution_timeout=timedelta(minutes=2))
def prepare():
    context = get_current_context()
    return prepare_run("/opt/airflow/work", context["dag"].dag_id + ":" + context["run_id"])


@task(retries=2, retry_delay=timedelta(seconds=10), execution_timeout=timedelta(minutes=2))
def audit(context):
    return review_backlog_audit(context)


@task(retries=2, retry_delay=timedelta(seconds=10), execution_timeout=timedelta(minutes=2))
def restore_check(context):
    return backup_restore_check(context)


@task(retries=2, retry_delay=timedelta(seconds=10), execution_timeout=timedelta(minutes=2))
def lifecycle(context):
    airflow_context = get_current_context()
    kill_phase = airflow_context["dag_run"].conf.get("kill_after_submit")
    if kill_phase is not None and kill_phase not in {"train", "eval"}:
        raise ValueError("kill_after_submit must be train or eval")

    def checkpoint(phase, path):
        if phase == kill_phase and airflow_context["ti"].try_number == 1:
            atomic_json(path.parent.parent / "worker-kill.json", {
                "phase": phase, "signal": "SIGKILL", "pid": os.getpid(),
                "try_number": 1, "job_sha256": sha256(path),
                "manifest_sha256": context["manifest_sha256"],
            })
            os.kill(os.getpid(), signal.SIGKILL)

    result = lifecycle_mock(context, checkpoint=checkpoint)
    if airflow_context["dag_run"].conf.get("inject_failure_once") is True and airflow_context["ti"].try_number == 1:
        raise RuntimeError("CPU recovery drill: worker failed after saving lifecycle state")
    return result


@task(retries=2, retry_delay=timedelta(seconds=10), execution_timeout=timedelta(minutes=2))
def registry(context):
    return registry_rollback_drill(context)


OPTIONS = {"schedule": None, "start_date": datetime(2026, 10, 24, tzinfo=UTC),
           "catchup": False, "max_active_runs": 1, "dagrun_timeout": timedelta(minutes=10),
           "tags": ["luma", "cpu", "mock"]}


@dag(dag_id="review_backlog_audit", **OPTIONS)
def review_dag():
    audit(prepare())


@dag(dag_id="backup_restore_check", **OPTIONS)
def backup_dag():
    restore_check(prepare())


@dag(dag_id="mlops_lifecycle_mock", **OPTIONS)
def lifecycle_dag():
    context = prepare()
    completed = lifecycle(context)
    completed >> registry(context)


review_dag()
backup_dag()
lifecycle_dag()
