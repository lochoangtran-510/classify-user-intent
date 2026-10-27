"""Retryable CPU jobs. Airflow is a thin adapter around this durable local ledger."""
from __future__ import annotations

import fcntl
import hashlib
import json
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from intent_mlops.assistant.operations import (
    atomic_json,
    backup_database,
    database_inventory,
    restore_database,
    sha256,
)
from intent_mlops.domain import ModelMetrics
from intent_mlops.evaluation.quality_gate import QualityGate
from intent_mlops.orchestration.continual_cycle import advance_cycle
from intent_mlops.registry.local import LocalModelRegistry
from intent_mlops.retraining.lineage import membership_summary


@contextmanager
def job_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Cycle is owned by another coordinator; retry later") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact escapes job workspace")
    return path


def prepare_run(workspace, run_key, *, inputs="inputs.json"):
    root = Path(workspace).resolve()
    request = root / "requests" / (hashlib.sha256(run_key.encode()).hexdigest() + ".json")
    with job_lock(str(request) + ".lock"):
        if request.exists():
            context = json.loads(request.read_text())
            load_run(context)
            return context
        source = _inside(root, inputs)
        manifest = json.loads(source.read_text())
        if manifest.get("mode") != "mock" or manifest.get("remote_jobs_enabled") is not False:
            raise ValueError("Initial background jobs are CPU/mock only")
        snapshot = _inside(root, manifest["snapshot"])
        if sha256(snapshot) != manifest["snapshot_sha256"]:
            raise ValueError("Snapshot checksum mismatch")
        database_inventory(snapshot)
        digest = sha256(source)
        directory = root / "runs" / digest
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "input.json", manifest)
        context = {"workspace": str(root), "directory": str(directory), "manifest_sha256": sha256(directory / "input.json")}
        atomic_json(request, context)
        return context


def load_run(context):
    root = Path(context["workspace"]).resolve()
    directory = Path(context["directory"]).resolve()
    if not directory.is_relative_to(root / "runs"):
        raise ValueError("Invalid run directory")
    manifest_path = directory / "input.json"
    if sha256(manifest_path) != context["manifest_sha256"]:
        raise ValueError("Run manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest["mode"] != "mock" or manifest["remote_jobs_enabled"] is not False:
        raise ValueError("Remote training is disabled")
    snapshot = _inside(root, manifest["snapshot"])
    if sha256(snapshot) != manifest["snapshot_sha256"]:
        raise ValueError("Pinned snapshot changed or is incomplete")
    return directory, manifest, snapshot


def review_backlog_audit(context):
    directory, manifest, snapshot = load_run(context)
    with job_lock(directory / "audit.lock"):
        with sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True) as c:
            report = {"schema": "luma-review-audit-v1", "snapshot_sha256": manifest["snapshot_sha256"],
                      "rules_version": manifest["rules_version"], "model": manifest["release"]["model_version"],
                      "schema_version": manifest["release"]["schema_version"],
                      "queue": [dict(zip(("intent", "status", "count"), row, strict=True)) for row in c.execute(
                          "SELECT e.predicted_intent, q.status, COUNT(*) FROM review_queue q JOIN prediction_events e ON e.id=q.event_id GROUP BY e.predicted_intent,q.status ORDER BY 1,2")],
                      "feedback": [], "dataset_snapshot_membership": membership_summary(c)}
            for table, label in (("assistant_activity_feedback", "proposed_intent"), ("support_label_feedback", "to_label")):
                exists = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
                if exists:
                    report["feedback"].extend({"source": table, "intent": row[0], "status": row[1],
                        "linked": bool(row[2]), "review_status": row[3], "count": row[4]} for row in c.execute(
                            f"SELECT f.{label}, f.status, f.event_id IS NOT NULL, q.status, COUNT(*) FROM {table} f LEFT JOIN review_queue q ON q.id=f.review_id GROUP BY 1,2,3,4 ORDER BY 1,2,3,4"))
        path = directory / "review-audit.json"
        atomic_json(path, report)
        return {"artifact": str(path), "sha256": sha256(path)}


def backup_restore_check(context):
    directory, manifest, snapshot = load_run(context)
    with job_lock(directory / "backup.lock"):
        backup = directory / "backup.db"
        if not backup.exists():
            backup_database(snapshot, backup, manifest["release"])
        with tempfile.TemporaryDirectory(dir=directory, prefix="restore-") as temporary:
            report = restore_database(backup, Path(temporary) / "app.db")
        report["snapshot_sha256"] = manifest["snapshot_sha256"]
        report["snapshot_age_seconds"] = (datetime.now(UTC) - datetime.fromisoformat(manifest["snapshot_created_at"])).total_seconds()
        report["rpo_schedule_enabled"] = False
        path = directory / "restore-report.json"
        atomic_json(path, report)
        return {"artifact": str(path), "sha256": sha256(path), "backup": str(backup)}


def lifecycle_mock(context, *, fault=None, checkpoint=None):
    """Uses the existing sub-cycle and gate; all remote references point to local fake files."""
    directory, manifest, _ = load_run(context)
    with job_lock(directory / "cycle.lock"):
        ledger = directory / "cycle.json"
        cycle = context["manifest_sha256"]

        def save(state):
            atomic_json(ledger, state)

        def remote_path(ref):
            return directory / "fake-jobs" / (hashlib.sha256(ref.encode()).hexdigest() + ".json")

        def submit(ref, phase):
            path = remote_path(ref)
            if not path.exists():
                atomic_json(path, {"reference": ref, "cycle": cycle, "phase": phase,
                                   "status": "COMPLETE", "metrics": manifest["fixture_metrics"]})
            if checkpoint is not None:
                checkpoint(phase, path)
            if fault == phase + "_lost_response":
                raise RuntimeError("Injected lost mock submit response")

        def status(ref):
            path = remote_path(ref)
            if not path.exists():
                return "UNKNOWN"
            record = json.loads(path.read_text())
            if record["cycle"] != cycle or record["reference"] != ref:
                raise ValueError("Mock job belongs to another cycle")
            return record["status"]

        def prepare_evaluation(state):
            record = json.loads(remote_path(state["training_ref"]).read_text())
            if record["metrics"] != manifest["fixture_metrics"]:
                raise ValueError("Training artifact checksum/content mismatch")
            return {"training_artifact": str(remote_path(state["training_ref"])),
                    "sha256": sha256(remote_path(state["training_ref"]))}

        def finish(state):
            artifact = state["evaluation_artifacts"]
            if sha256(artifact["training_artifact"]) != artifact["sha256"]:
                raise ValueError("Training artifact changed before evaluation")
            evaluation = json.loads(remote_path(state["evaluation_ref"]).read_text())
            if evaluation["metrics"] != manifest["fixture_metrics"]:
                raise ValueError("Evaluation output differs from pinned fixture")
            metrics = ModelMetrics(**evaluation["metrics"])
            decision = QualityGate(**manifest["policy"]).evaluate(metrics)
            return {**asdict(decision), "metrics": metrics.to_dict(), "input_sha256": cycle}

        if ledger.exists():
            state = json.loads(ledger.read_text())
        else:
            state = {"phase": "TRAIN_SUBMITTING", "training_ref": "mock/train/" + cycle,
                     "evaluation_ref": "mock/evaluate/" + cycle, "input_sha256": cycle}
            save(state)  # Persist intent before dispatch.
            if fault == "before_train_dispatch":
                raise RuntimeError("Injected worker death before dispatch")
            submit(state["training_ref"], "train")
        for _ in range(6):
            state = advance_cycle(state, status=status, prepare_evaluation=prepare_evaluation,
                submit_evaluation=lambda s: submit(s["evaluation_ref"], "eval"), finish=finish, save=save)
            if state["phase"] in {"DECISION_READY", "FAILED", "NEEDS_ATTENTION"}:
                break
        if state["phase"] != "DECISION_READY":
            raise RuntimeError("Mock cycle requires attention: " + state["phase"])
        path = directory / "lifecycle-report.json"
        atomic_json(path, state)
        return {"artifact": str(path), "sha256": sha256(path), "phase": state["phase"]}


def registry_rollback_drill(context, *, fault=None):
    directory, manifest, _ = load_run(context)
    with job_lock(directory / "cycle.lock"):
        state = json.loads((directory / "cycle.json").read_text())
        if state["phase"] != "DECISION_READY":
            raise ValueError("A completed quality decision is required")
        if state["decision"]["input_sha256"] != context["manifest_sha256"]:
            raise ValueError("Decision belongs to another input")
        # Re-run the shared gate; no duplicate policy in this adapter.
        metrics = ModelMetrics(**state["decision"]["metrics"])
        accepted = QualityGate(**manifest["policy"]).evaluate(metrics).accepted
        # This registry is confined to the cycle directory and can never be the serving registry.
        registry = LocalModelRegistry(directory / "mock-registry.json")
        versions = registry.list_versions()
        baseline = next((r for r in versions if r["metadata"].get("fixture") == "baseline"), None)
        if baseline is None:
            model = registry.register_candidate(directory, metrics, {"fixture": "baseline"})
            registry.promote(model)
            baseline = {"version": model.version}
        candidate = next((r for r in registry.list_versions() if r["metadata"].get("cycle") == context["manifest_sha256"]), None)
        if candidate is None:
            model = registry.register_candidate(directory, metrics, {"cycle": context["manifest_sha256"], "fixture": "candidate"})
            candidate = {"version": model.version}
        record = directory / "registry-drill.json"
        if record.exists():
            report = json.loads(record.read_text())
            if registry.get_alias("champion").version != baseline["version"]:
                raise ValueError("Rollback alias changed after drill")
            return {"artifact": str(record), "sha256": sha256(record)}
        if accepted:
            progress = directory / "registry-progress.json"
            phase = json.loads(progress.read_text())["phase"] if progress.exists() else "PROMOTING"
            if phase == "PROMOTING":
                atomic_json(progress, {"phase": "PROMOTING"})
                if registry.get_alias("champion").version != candidate["version"]:
                    registry.promote_version(candidate["version"])
                if fault == "after_promote":
                    raise RuntimeError("Injected process death after mock promotion")
                atomic_json(progress, {"phase": "ROLLING_BACK"})
            if registry.get_alias("champion").version != baseline["version"]:
                registry.promote_version(baseline["version"])
            if fault == "after_rollback":
                raise RuntimeError("Injected process death after mock rollback")
        report = {"mode": "mock", "accepted": accepted, "candidate": candidate["version"],
                  "champion_after_rollback": registry.get_alias("champion").version,
                  "registered_versions": len(registry.list_versions()), "input_sha256": context["manifest_sha256"]}
        atomic_json(record, report)
        return {"artifact": str(record), "sha256": sha256(record)}
