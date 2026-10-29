"""Private, quiesced application/Airflow backup and isolated database restore on the VM.

The recovery bundle includes private service configuration and credentials. It must
only be placed in the private pilot bucket; never upload it as a GitHub artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("SQLite integrity failed")
        result = {}
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
            quoted = '"' + name.replace('"', '""') + '"'
            rows = sorted(json.dumps(row, default=lambda x: x.hex()) for row in db.execute(f"SELECT * FROM {quoted}"))
            result[name] = {"count": len(rows), "sha256": hashlib.sha256("\n".join(rows).encode()).hexdigest()}
        return result


class Snapshot:
    def __init__(self, app, background):
        self.app, self.background = Path(app).resolve(), Path(background).resolve()
        self.compose = ["docker", "compose", "-f", str(self.background / "compose.json")]

    def cmd(self, *args, input=None):
        return subprocess.run([*self.compose, *args], input=input, check=True, capture_output=True, timeout=240).stdout

    def sql(self, sql, database="airflow"):
        return self.cmd("exec", "-T", "postgres", "psql", "-U", "airflow", "-d", database,
                        "-X", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-c", sql).decode().strip()

    def postgres_inventory(self, database="airflow"):
        result = {}
        for name in self.sql("SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename", database).splitlines():
            quoted = '"' + name.replace('"', '""') + '"'
            value = self.sql(f"SELECT count(*),md5(coalesce(string_agg(row_to_json(t)::text,E'\\n' ORDER BY row_to_json(t)::text),'')) FROM {quoted} t", database)
            count, checksum = value.split("|")
            result[name] = {"count": int(count), "md5": checksum}
        return result

    def backup(self, destination):
        destination = Path(destination).resolve()
        if destination.is_relative_to(self.app / "app") or destination.is_relative_to(self.background):
            raise ValueError("Backup must be outside live databases and DAG workspace")
        destination.mkdir(parents=True, mode=0o700, exist_ok=False)
        os.umask(0o077)
        started = time.monotonic()
        snapshot = destination / "snapshot"
        snapshot.mkdir(mode=0o700)
        self.cmd("stop", "scheduler", "dag-processor", "airflow-web")
        try:
            active = self.sql("SELECT count(*) FROM dag_run WHERE state IN ('running','queued')")
            if active != "0":
                raise ValueError("Drain active/queued DAGs before snapshot")
            # SQLite's backup API includes committed WAL. App may serve new writes afterward.
            with sqlite3.connect((self.app / "app/app.db").as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(snapshot / "app.db") as dst:
                src.backup(dst)
            captured_at = datetime.now(UTC).isoformat()
            sqlite_inventory = inventory(snapshot / "app.db")
            pg_inventory = self.postgres_inventory()
            (snapshot / "airflow.dump").write_bytes(self.cmd("exec", "-T", "postgres", "pg_dump", "-U", "airflow", "-d", "airflow", "-Fc"))
            for name in ("config", "secrets"):
                shutil.copytree(self.app / name, snapshot / name)
            shutil.copy2(self.app / "compose.json", snapshot / "application-compose.json")
            shutil.copy2(self.background / "compose.json", snapshot / "airflow-compose.json")
            work = snapshot / "work"
            work.mkdir()
            for name in ("inputs.json", "snapshots", "runs", "requests"):
                source = self.background / "work" / name
                if source.is_dir():
                    shutil.copytree(source, work / name)
                elif source.is_file():
                    shutil.copy2(source, work / name)
            report = {"schema": "luma-system-snapshot-v1", "captured_at": captured_at,
                      "sqlite": sqlite_inventory, "postgres": pg_inventory,
                      "files": {str(p.relative_to(snapshot)): sha(p) for p in snapshot.rglob("*") if p.is_file()},
                      "backup_seconds": time.monotonic() - started,
                      "credentials_in_private_bundle": True}
            (snapshot / "manifest.json").write_text(json.dumps(report, indent=2))
            with tarfile.open(destination / "bundle.tar.gz", "w:gz") as archive:
                archive.add(snapshot, arcname="snapshot")
            return {"status": "backed_up", "captured_at": captured_at,
                    "sha256": sha(destination / "bundle.tar.gz"), "backup_seconds": report["backup_seconds"],
                    "sqlite_tables": len(sqlite_inventory), "postgres_tables": len(pg_inventory)}
        finally:
            self.cmd("up", "-d", "--wait", "--wait-timeout", "180", "scheduler", "dag-processor", "airflow-web")

    def restore(self, bundle, destination):
        destination = Path(destination).resolve()
        if destination.is_relative_to(self.app) or destination.is_relative_to(self.background):
            raise ValueError("Restore cannot target live service directories")
        destination.mkdir(parents=True, mode=0o700, exist_ok=False)
        os.umask(0o077)
        started = time.monotonic()
        with tarfile.open(bundle, "r:gz") as archive:
            members = archive.getmembers()
            if sum(m.size for m in members) > 2**30:
                raise ValueError("Recovery archive exceeds 1 GiB")
            for member in members:
                if not (member.isfile() or member.isdir()) or not (destination / member.name).resolve().is_relative_to(destination):
                    raise ValueError("Unsafe recovery archive member")
            archive.extractall(destination, filter="data")
        snapshot = destination / "snapshot"
        report = json.loads((snapshot / "manifest.json").read_text())
        for name, checksum in report["files"].items():
            path = (snapshot / name).resolve()
            if not path.is_relative_to(snapshot) or sha(path) != checksum:
                raise ValueError("Recovery file checksum mismatch")
        if inventory(snapshot / "app.db") != report["sqlite"]:
            raise ValueError("Recovered SQLite data/relationships differ")
        database = "restore_" + datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
        self.cmd("exec", "-T", "postgres", "createdb", "-U", "airflow", database)
        self.cmd("exec", "-T", "postgres", "pg_restore", "-U", "airflow", "-d", database,
                 "--exit-on-error", "--no-owner", input=(snapshot / "airflow.dump").read_bytes())
        if self.postgres_inventory(database) != report["postgres"]:
            raise ValueError("Recovered Airflow metadata differs")
        return {"status": "databases_restored", "sqlite_tables": len(report["sqlite"]),
                "postgres_tables": len(report["postgres"]), "files_verified": len(report["files"]),
                "database_restore_seconds": time.monotonic() - started, "isolated_database": database,
                "captured_at": report["captured_at"],
                "limitations": "Database restore only; service RTO and credential/browser acceptance require separate checks"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["backup", "restore"])
    parser.add_argument("--app", required=True, type=Path)
    parser.add_argument("--background", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    collector = Snapshot(args.app, args.background)
    result = collector.backup(args.destination) if args.command == "backup" else collector.restore(args.bundle, args.destination)
    print(json.dumps(result, indent=2))
