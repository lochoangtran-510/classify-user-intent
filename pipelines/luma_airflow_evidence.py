"""Verify and export evidence from the isolated Airflow SIGKILL drill (read-only)."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from intent_mlops.assistant.operations import atomic_json, sha256


def command(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def collect(workspace, project, output):
    workspace = Path(workspace).resolve()
    def query(sql):
        return json.loads(command("docker", "exec", project + "-postgres-1", "psql", "-U", "airflow", "-d", "airflow", "-t", "-A", "-c",
                                 "SELECT COALESCE(json_agg(t),'[]') FROM (" + sql + ") t"))

    runs = query("SELECT dag_id,run_id,state,start_date,end_date FROM dag_run ORDER BY run_id")
    tasks = query("SELECT dag_id,run_id,task_id,state,try_number FROM task_instance ORDER BY run_id,task_id")
    cases = []
    for directory in sorted((workspace / "runs").iterdir()):
        marker = directory / "worker-kill.json"
        if not marker.exists():
            continue
        killed = json.loads(marker.read_text())
        cycle = json.loads((directory / "cycle.json").read_text())
        registry = json.loads((directory / "registry-drill.json").read_text())
        jobs = list((directory / "fake-jobs").glob("*.json"))
        assert len(jobs) == 2 and {json.loads(p.read_text())["phase"] for p in jobs} == {"train", "eval"}
        assert killed["job_sha256"] in {sha256(p) for p in jobs}
        assert cycle["phase"] == "DECISION_READY"
        assert registry["registered_versions"] == 2 and registry["champion_after_rollback"] == "1"
        assert killed["manifest_sha256"] == sha256(directory / "input.json")
        manifest = json.loads((directory / "input.json").read_text())
        assert sha256(workspace / manifest["snapshot"]) == manifest["snapshot_sha256"]
        cases.append({"kill": killed, "final_phase": cycle["phase"], "job_count": len(jobs),
                      "job_hashes": sorted(sha256(p) for p in jobs), "registry": registry,
                      "snapshot_unchanged": True})
    assert {c["kill"]["phase"] for c in cases} == {"train", "eval"}
    assert all(r["state"] == "success" for r in runs)
    assert {r["dag_id"] for r in runs} == {"mlops_lifecycle_mock", "review_backlog_audit", "backup_restore_check"}
    for phase in ("train", "eval"):
        task = next(t for t in tasks if t["run_id"] == "kill-" + phase and t["task_id"] == "lifecycle")
        assert task["state"] == "success" and task["try_number"] == 2
    history = query("SELECT dag_id,run_id,task_id,try_number,state FROM task_instance_history ORDER BY run_id,task_id,try_number")
    logs = subprocess.run(["docker", "logs", project + "-scheduler-1"], check=True, capture_output=True, text=True)
    lines = (logs.stdout + logs.stderr).splitlines()
    failures = []
    for phase in ("train", "eval"):
        run_id = "kill-" + phase
        assert any(h["run_id"] == run_id and h["task_id"] == "lifecycle" and h["try_number"] == 1 and h["state"] == "failed" for h in history)
        assert any("Detected zombie job" in line and "'" + run_id + "'" in line for line in lines)
        failures.append({"run_id": run_id, "first_attempt": "failed", "scheduler_detected_zombie": True,
                         "signal_requested_by_checkpoint": "SIGKILL"})
    image = command("docker", "inspect", project + "-scheduler-1", "--format", "{{.Image}}")
    report = {"mode": "CPU/mock", "executor": "LocalExecutor", "airflow_version": "2.11.0",
              "image_id": image, "schedule": None, "runs": runs, "tasks": tasks,
              "killed_processes": failures, "attempt_history": history, "cases": cases, "status": "passed"}
    atomic_json(output, report)
    return {"report": str(output), "sha256": sha256(output), "status": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.workspace, args.project, args.output), indent=2))


if __name__ == "__main__":
    main()
