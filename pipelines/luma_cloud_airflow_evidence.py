"""Exercise the three manual DAGs, auth and restart against an isolated Airflow deployment."""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from pipelines.luma_cloud_snapshot import Snapshot


def collect(root, output, *, port=8283):
    root = Path(root).resolve()
    config = json.loads((root / "compose.json").read_text())
    marker = json.loads((root / "deployment.json").read_text())
    if marker["mode"] != "CPU/mock" or marker["production_database_mounted"]:
        raise ValueError("Only the isolated manual CPU/mock deployment is accepted")
    db = Snapshot(root.parent / "unused-app", root)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 240
    dags = {"review_backlog_audit", "backup_restore_check", "mlops_lifecycle_mock"}
    with httpx.Client(base_url=base, timeout=20, trust_env=False) as client:
        assert client.get("/api/v2/dags").status_code == 401
        password = config["services"]["airflow-init"]["environment"]["AIRFLOW_ADMIN_PASSWORD"]
        token = client.post("/auth/token", json={"username": "luma-admin", "password": password}).raise_for_status().json()["access_token"]
        client.headers["Authorization"] = "Bearer " + token
        while True:
            found = client.get("/api/v2/dags", params={"limit": 100}).raise_for_status().json()["dags"]
            if dags <= {d["dag_id"] for d in found}:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("DAG registration did not finish")
            time.sleep(3)
        run_id = "acceptance-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        for dag in sorted(dags):
            client.patch(f"/api/v2/dags/{dag}", json={"is_paused": False}).raise_for_status()
            body = {"dag_run_id": run_id, "logical_date": datetime.now(UTC).isoformat(), "conf": {}}
            client.post(f"/api/v2/dags/{dag}/dagRuns", json=body).raise_for_status()
            assert client.post(f"/api/v2/dags/{dag}/dagRuns", json=body).status_code == 409
        deadline = time.monotonic() + 300
        while True:
            states = {dag: client.get(f"/api/v2/dags/{dag}/dagRuns/{run_id}").raise_for_status().json()["state"] for dag in dags}
            if "failed" in states.values():
                raise RuntimeError("A manual DAG failed: " + json.dumps(states))
            if set(states.values()) == {"success"}:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("DAG execution exceeded five minutes")
            time.sleep(3)
        before = db.sql("SELECT count(*) FROM dag_run")
        db.cmd("restart", "scheduler", "dag-processor", "airflow-web")
        db.cmd("up", "-d", "--wait", "--wait-timeout", "180")
        assert db.sql("SELECT count(*) FROM dag_run") == before
        result = {"schema": "luma-airflow-acceptance-v1", "status": "passed",
                  "observed_at": datetime.now(UTC).isoformat(), "run_id": run_id,
                  "dag_states": states, "dag_count_after_restart": int(before),
                  "duplicate_run_rejected": True, "anonymous_api_rejected": True,
                  "authenticated_api": True, "no_new_dag_after_restart": True,
                  "airflow_image": config["services"]["scheduler"]["image"],
                  "postgres_image": config["services"]["postgres"]["image"],
                  "schedule": None, "catchup": False, "gpu_invoked": False,
                  "limits": "Container restart; a GCP VM stop/start requires separate evidence"}
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8283)
    args = parser.parse_args()
    print(json.dumps(collect(args.root, args.output, port=args.port), indent=2))
