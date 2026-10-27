"""Local, explicit operational commands. Never submit GPU jobs or change serving models."""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml

from intent_mlops.assistant.activities import ActivityStore
from intent_mlops.assistant.operations import (
    atomic_json,
    backup_database,
    release_metadata,
    restore_database,
    sha256,
)
from intent_mlops.bootstrap import build_container
from intent_mlops.config import PROJECT_ROOT
from intent_mlops.orchestration.local_jobs import (
    backup_restore_check,
    lifecycle_mock,
    prepare_run,
    registry_rollback_drill,
    review_backlog_audit,
)
from intent_mlops.support.store import SupportStore


def prepare_demo(workspace):
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    if (workspace / "inputs.json").exists():
        raise ValueError("Use a new workspace to preserve the pinned inputs of existing runs")
    config = yaml.safe_load((PROJECT_ROOT / "configs/support_mock.yaml").read_text())
    config["paths"] = {key: str(workspace / "demo" / key) for key in config["paths"]}
    config["paths"]["database"] = str(workspace / "demo/app.db")
    config_path = workspace / "demo-config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    container = build_container(config_path)
    store = SupportStore(container.repository)
    store.seed_demo()
    ActivityStore(store).seed_demo()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    release = release_metadata(container, config_path, commit=commit, image_digest="local-fixture-not-a-release")
    release["workspace_dirty"] = bool(subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout)
    snapshot = workspace / "snapshots/demo.db"
    backup_database(container.repository.database_path, snapshot, release)
    metrics = {"macro_f1": .91, "old_intent_f1": .92, "new_intent_f1": .86,
               "harmonic_f1": .889, "ood_auroc": .93, "ood_fpr95": .11,
               "forgetting": .018, "training_time_sec": 0.0}
    manifest = {"schema": "luma-jobs-v1", "mode": "mock", "remote_jobs_enabled": False,
                "snapshot": "snapshots/demo.db", "snapshot_sha256": sha256(snapshot),
                "snapshot_created_at": datetime.now(UTC).isoformat(), "release": release,
                "fixture_metrics": metrics, "rules_version": "review-lineage-v1",
                "policy": {"max_old_f1_drop": .02, "min_new_f1": .80, "max_overall_f1_drop": .01}}
    atomic_json(workspace / "inputs.json", manifest)
    env = workspace / "airflow.env"
    descriptor = os.open(env, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write("AIRFLOW_DB_PASSWORD=" + secrets.token_hex(24) + "\n")
        stream.write("AIRFLOW_ADMIN_PASSWORD=" + secrets.token_hex(24) + "\n")
        stream.write("AIRFLOW_FERNET_KEY=" + base64.urlsafe_b64encode(secrets.token_bytes(32)).decode() + "\n")
        stream.write("AIRFLOW_WEB_SECRET=" + secrets.token_hex(32) + "\n")
        stream.write("LUMA_JOB_WORKSPACE=" + str(workspace) + "\n")
    return {"workspace": str(workspace), "snapshot_sha256": manifest["snapshot_sha256"], "mode": "mock"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-demo")
    prepare.add_argument("--workspace", type=Path, required=True)
    jobs = sub.add_parser("jobs")
    jobs.add_argument("--workspace", type=Path, required=True)
    jobs.add_argument("--run-key", required=True)
    backup = sub.add_parser("backup")
    backup.add_argument("--source", type=Path, required=True)
    backup.add_argument("--destination", type=Path, required=True)
    backup.add_argument("--release", type=Path, required=True)
    restore = sub.add_parser("restore")
    restore.add_argument("--backup", type=Path, required=True)
    restore.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare-demo":
        result = prepare_demo(args.workspace)
    elif args.command == "jobs":
        context = prepare_run(args.workspace, args.run_key)
        result = {"context": context, "audit": review_backlog_audit(context),
                  "restore": backup_restore_check(context), "lifecycle": lifecycle_mock(context),
                  "registry": registry_rollback_drill(context)}
    elif args.command == "backup":
        result = backup_database(args.source, args.destination, json.loads(args.release.read_text()))
    else:
        result = restore_database(args.backup, args.destination)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
