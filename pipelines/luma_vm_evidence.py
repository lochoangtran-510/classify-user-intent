"""Exercise a dedicated VM rehearsal: HTTP retry, DAG persistence, backup and recreate.

This deliberately stops its own Compose project. It never accepts a production config.
Raw databases, dumps, env files and tokens stay in the private runtime workspace.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import httpx

from intent_mlops.assistant.operations import (
    atomic_json,
    backup_database,
    database_inventory,
    restore_database,
    sha256,
)
from intent_mlops.config import PROJECT_ROOT
from pipelines.smoke_assistant import smoke


class Rehearsal:
    def __init__(self, workspace):
        self.root = Path(workspace).resolve()
        self.marker = json.loads((self.root / "rehearsal.json").read_text())
        if (self.marker.get("schema") != "luma-vm-rehearsal-v1"
                or self.marker.get("mode") != "mock"
                or self.marker.get("workspace") != str(self.root)):
            raise ValueError("Only a dedicated mock rehearsal is allowed")
        self.command = ["docker", "compose", "--env-file", str(self.root / "vm.env"),
                        "--project-name", self.marker["project"],
                        "-f", str(PROJECT_ROOT / "compose.vm.yaml"),
                        "-f", str(PROJECT_ROOT / "compose.vm-rehearsal.yaml")]
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("LUMA_", "AIRFLOW_", "COMPOSE_", "LOCAL_UID", "LOCAL_GID"))}
        config = json.loads(self.compose("config", "--format", "json").stdout)
        self.validate(config)

    def compose(self, *args, input=None, stdout=subprocess.PIPE, timeout=300):
        result = subprocess.run([*self.command, *args], cwd=PROJECT_ROOT, env=self.env,
                                input=input, stdout=stdout, stderr=subprocess.PIPE, timeout=timeout,
                                check=False)
        if result.returncode:
            # Config/initialization output can contain secrets. Keep it private.
            fd = os.open(self.root / "last-error.log", os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write((result.stdout or b"") + result.stderr)
            raise RuntimeError(f"Compose {args[0]} failed; inspect private last-error.log")
        return result

    def validate(self, config):
        expected = {"assistant", "staff", "postgres", "airflow-init", "scheduler", "airflow-web"}
        if set(config["services"]) != expected:
            raise ValueError("Unexpected services in rehearsal")
        app_config = self.root / "config/application.yaml"
        import yaml
        settings = yaml.safe_load(app_config.read_text())
        if settings["model"]["backend"] != "mock" or settings["app"]["environment"] != "support-demo":
            raise ValueError("Rehearsal requires an explicit mock application")
        for name, service in config["services"].items():
            if service.get("privileged") or service.get("devices") or service.get("gpus"):
                raise ValueError("Rehearsal must not access devices")
            for port in service.get("ports", []):
                if port.get("host_ip") != "127.0.0.1":
                    raise ValueError("Rehearsal ports must stay on loopback")
            for volume in service.get("volumes", []):
                if volume["type"] != "bind" or not Path(volume["source"]).resolve().is_relative_to(self.root):
                    raise ValueError("All data mounts must belong to the rehearsal workspace")
            if name in {"assistant", "staff"} and service["image"] != self.marker["app_image"]:
                raise ValueError("Application image changed since preparation")
            if name in {"scheduler", "airflow-init", "airflow-web"} and service["image"] != self.marker["airflow_image"]:
                raise ValueError("Airflow image changed since preparation")
        for secret in config.get("secrets", {}).values():
            if not Path(secret["file"]).resolve().is_relative_to(self.root):
                raise ValueError("Rehearsal cannot mount external credentials")

    def sql(self, sql, database="airflow"):
        return self.compose("exec", "-T", "postgres", "psql", "-U", "airflow", "-d", database,
                            "-X", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-c", sql).stdout.decode().strip()

    def pg_inventory(self, database="airflow"):
        tables = self.sql("SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename", database).splitlines()
        inventory = {}
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            value = self.sql(f"SELECT count(*), md5(coalesce(string_agg(row_to_json(t)::text, E'\\n' "
                             f"ORDER BY row_to_json(t)::text), '')) FROM {quoted} t", database)
            count, digest = value.split("|")
            inventory[table] = {"count": int(count), "content_md5": digest}
        return inventory

    def wait_dag(self):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            state = self.sql("SELECT state FROM dag_run WHERE dag_id='backup_restore_check' AND run_id='vm-rehearsal'")
            if state == "success":
                return
            if state == "failed":
                raise RuntimeError("Backup DAG failed")
            time.sleep(3)
        raise TimeoutError("Backup DAG did not finish")

    def stop_and_report(self, report):
        try:
            self.compose("down", "--timeout", "60")
            report["services_stopped"] = True
        except Exception:
            report["status"] = "failed"
            report["services_stopped"] = False
            raise
        finally:
            if report["status"] != "passed":
                report["status"] = "failed"
            atomic_json(self.root / "evidence/vm-rehearsal.json", report)

    def run(self):
        if self.compose("ps", "-aq").stdout.strip():
            raise ValueError("Verification requires a fresh project; prepare a new workspace")
        base = f"http://127.0.0.1:{self.marker['http_port']}"
        report = {"status": "running", "mode": "local-cpu-mock", "cloud_verified": False,
                  "project": self.marker["project"], "images": {
                      "application": self.marker["app_image"], "airflow": self.marker["airflow_image"]},
                  "checks": []}
        try:
            print("Starting isolated services", flush=True)
            self.compose("up", "-d", "--wait", "--wait-timeout", "240", timeout=300)
            smoke(base, self.root / "evidence")
            report["checks"].append("http_business_smoke")
            with httpx.Client(base_url=base, timeout=20) as client:
                login = client.post("/assistant/api/demo/login", json={"profile_id": "customer-linh"}).raise_for_status().json()
                headers = {"Authorization": "Bearer " + login["access_token"], "Idempotency-Key": "vm-persistence-intake"}
                request = client.post("/assistant/api/requests", headers=headers,
                                      json={"text": "Please remind me to call the dentist"}).raise_for_status().json()
                headers["Idempotency-Key"] = "vm-persistence-receipt"
                payload = {"request_id": request["id"], "kind": "reminder", "confirmed": True,
                           "parameters": {"title": "VM persistence", "due_at": "2099-11-01T09:00:00+07:00"}}
                receipt = client.post("/assistant/api/activities", headers=headers, json=payload).raise_for_status().json()
                print("Running the manual backup DAG", flush=True)
                deadline = time.monotonic() + 120
                while self.sql("SELECT count(*) FROM dag WHERE dag_id='backup_restore_check'") != "1":
                    if time.monotonic() > deadline:
                        raise TimeoutError("DAG was not registered")
                    time.sleep(3)
                self.compose("exec", "-T", "scheduler", "airflow", "dags", "unpause", "backup_restore_check")
                self.compose("exec", "-T", "scheduler", "airflow", "dags", "trigger", "backup_restore_check", "--run-id", "vm-rehearsal")
                self.wait_dag()
                print("Stopping writers and verifying both database backups", flush=True)
                self.compose("stop", "staff", "assistant", "scheduler", "airflow-web")
                app_before = database_inventory(self.root / "app/app.db")
                pg_before = self.pg_inventory()
                backup = self.root / "backups/verified"
                backup.mkdir(mode=0o700)
                app_manifest = backup_database(self.root / "app/app.db", backup / "app.db", {
                    "mode": "mock", "image": self.marker["app_image"]})
                restored = restore_database(backup / "app.db", backup / "restored-app.db")
                assert restored["inventory"] == app_before
                fd = os.open(backup / "airflow.dump", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    self.compose("exec", "-T", "postgres", "pg_dump", "-U", "airflow", "-d", "airflow", "-Fc", stdout=stream)
                self.compose("exec", "-T", "postgres", "createdb", "-U", "airflow", "vm_restore_verify")
                self.compose("exec", "-T", "postgres", "pg_restore", "-U", "airflow", "-d", "vm_restore_verify",
                             "--exit-on-error", "--no-owner", input=(backup / "airflow.dump").read_bytes())
                assert self.pg_inventory("vm_restore_verify") == pg_before
                assert self.pg_inventory() == pg_before
                assert database_inventory(self.root / "app/app.db") == app_before
                for name in ("inputs.json", "snapshots", "runs", "requests"):
                    source = self.root / "airflow/work" / name
                    target = backup / "work" / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if source.is_dir():
                        shutil.copytree(source, target)
                    else:
                        shutil.copy2(source, target)
                work_hashes = {str(p.relative_to(backup / "work")): sha256(p)
                               for p in sorted((backup / "work").rglob("*")) if p.is_file()}
                report["backups"] = {"sqlite_sha256": app_manifest["sha256"],
                                     "postgres_sha256": sha256(backup / "airflow.dump"),
                                     "sqlite_tables": len(app_before["tables"]),
                                     "postgres_tables": len(pg_before), "work_files": work_hashes,
                                     "sqlite_restore_seconds": restored["restore_seconds"]}
                report["checks"].extend(["manual_backup_dag", "sqlite_restore_all_tables",
                                         "postgres_restore_all_tables", "backup_did_not_change_sources"])
                print("Recreating containers with the same persistent directories", flush=True)
                self.compose("down", "--timeout", "60")
                # Starting Postgres alone lets us compare metadata before scheduler heartbeat writes.
                self.compose("up", "-d", "--wait", "postgres")
                assert self.pg_inventory() == pg_before
                assert database_inventory(self.root / "app/app.db") == app_before
                self.compose("up", "-d", "--wait", "--wait-timeout", "240", timeout=300)
                repeated = client.post("/assistant/api/activities", headers=headers, json=payload).raise_for_status().json()
                assert repeated == receipt
                current = client.get("/assistant/api/activities/" + receipt["id"], headers=headers).raise_for_status().json()
                assert current == receipt
                inventory = database_inventory(self.root / "app/app.db")
                for table in ("assistant_activities", "assistant_activity_receipts"):
                    assert inventory["tables"][table] == app_before["tables"][table]
                assert self.sql("SELECT count(*) FROM dag_run WHERE dag_id='backup_restore_check'") == "1"
                assert self.sql("SELECT state FROM dag_run WHERE dag_id='backup_restore_check' AND run_id='vm-rehearsal'") == "success"
                report["checks"].extend(["sqlite_survives_container_recreation", "airflow_metadata_survives_container_recreation",
                                         "session_and_receipt_retry_survive", "no_duplicate_activity_or_dag_run"])
                report["status"] = "passed"
        finally:
            print("Stopping the rehearsal; preserving data and evidence", flush=True)
            self.stop_and_report(report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(Rehearsal(args.workspace).run(), indent=2))


if __name__ == "__main__":
    main()
