"""Manual-only CPU DAGs; no provider clients, weights, or production database mounts."""
import json
import os
import signal
from datetime import UTC, datetime, timedelta

try:
    from airflow.sdk import dag, get_current_context, task
except ImportError:  # Retain the separately recorded Airflow 2 local rehearsal.
    from airflow.decorators import dag, task
    from airflow.operators.python import get_current_context

from intent_mlops.ops.storage import atomic_json, sha256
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


LIVE_SCHEDULES = os.environ.get("LUMA_AIRFLOW_LIVE_SCHEDULES") == "1"
BASE_OPTIONS = {"start_date": datetime(2026, 10, 24, tzinfo=UTC),
                "catchup": False, "max_active_runs": 1, "dagrun_timeout": timedelta(minutes=10)}
OPTIONS = {**BASE_OPTIONS, "schedule": None, "tags": ["luma", "cpu", "mock"]}
DAILY_OPTIONS = {**BASE_OPTIONS, "schedule": "@daily" if LIVE_SCHEDULES else None,
                 "tags": ["luma", "ops", "scheduled" if LIVE_SCHEDULES else "manual"]}
CONTINUAL_OPTIONS = {**BASE_OPTIONS, "schedule": "*/15 * * * *" if LIVE_SCHEDULES else None,
                     "tags": ["luma", "continual", "mlops"]}


@task(retries=1, retry_delay=timedelta(seconds=30), execution_timeout=timedelta(minutes=5))
def continual_lifecycle_tick():
    """Run one non-blocking tick of Steps 2 -> 3 -> 4 -> 5 over Luma SQLite."""
    from pathlib import Path

    from intent_mlops.config import PROJECT_ROOT, load_settings
    from intent_mlops.db.repository import SQLiteRepository
    from intent_mlops.orchestration.live_lifecycle import run_continual_lifecycle_tick
    from intent_mlops.registry.factory import build_model_registry

    config_path = os.environ.get("INTENT_MLOPS_CONFIG", str(PROJECT_ROOT / "configs/modal_runtime.yaml"))
    settings = load_settings(config_path)
    repo = SQLiteRepository(settings.paths.database)
    repo.initialize()
    parent_dir = Path(os.environ.get("LUMA_CHAMPION_PARENT_DIR", "/srv/luma/models/champion"))
    manifest = json.loads(Path(settings.model.serving_manifest).read_text()) if settings.model.serving_manifest else {}
    return run_continual_lifecycle_tick(
        repository=repo,
        work_dir=Path(os.environ.get("LUMA_LIFECYCLE_WORK_DIR", "/opt/airflow/work/continual")),
        champion_version=settings.model.version,
        schema_version=settings.model.schema_version,
        champion_schema={"intents": sorted(manifest.get("intent_to_domain", {})), "oos_label": "oos",
                         "schema_version": settings.model.schema_version},
        parent_model={"model_version": settings.model.version, "base_model": manifest.get("base_model", "Qwen/Qwen3-4B-Instruct-2507")},
        replay_pool_path=parent_dir / "replay-pool.jsonl",
        validation_pool_path=PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1/validation_pool.jsonl",
        training_policy={"initialization": "champion_adapter", "epochs": 2, "lr": 1e-4},
        kaggle_owner=os.environ.get("LUMA_KAGGLE_OWNER", "luma-operator"),
        parent_bundle=parent_dir,
        parent_kernel=os.environ.get("LUMA_PARENT_KERNEL", "luma-operator/champion-v6"),
        detector_bundle=parent_dir,
        detector_kernel=os.environ.get("LUMA_DETECTOR_KERNEL", "luma-operator/detector-v6"),
        registry=build_model_registry(settings),
        serving_pointer_path=os.environ.get("LUMA_ACTIVE_SERVING_POINTER", "/srv/luma/models/active-serving.json"),
        mode=os.environ.get("LUMA_COORDINATOR_MODE", "dry_run"),
        max_training_jobs=int(os.environ.get("LUMA_MAX_TRAINING_JOBS", "1")),
    )


@dag(dag_id="review_backlog_audit", **DAILY_OPTIONS)
def review_dag():
    audit(prepare())


@dag(dag_id="backup_restore_check", **DAILY_OPTIONS)
def backup_dag():
    restore_check(prepare())


@dag(dag_id="mlops_lifecycle_mock", **OPTIONS)
def lifecycle_dag():
    context = prepare()
    completed = lifecycle(context)
    completed >> registry(context)


@dag(dag_id="luma_continual_lifecycle", **CONTINUAL_OPTIONS)
def continual_lifecycle_dag():
    continual_lifecycle_tick()


review_dag()
backup_dag()
lifecycle_dag()
continual_lifecycle_dag()
