"""Fresh SQLite backup and isolated recovery; no HTTP, identity or GPU access.

Run in the deployed image with the source directory mounted read-only and a new
private workspace on the data disk. Only the sanitized report may be published.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, time

from intent_mlops.assistant.activities import ActivityStore
from intent_mlops.assistant.operations import (
    atomic_json,
    backup_database,
    database_inventory,
    restore_database,
    sha256,
)
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.support.store import SupportStore, fingerprint


def replay_receipts(database):
    """Exercise application stores on the restored copy, without a model gateway."""
    support = SupportStore(SQLiteRepository(database))
    activities = ActivityStore(support)
    before = database_inventory(database)
    with support.connect() as c:
        requests = c.execute("SELECT * FROM support_requests").fetchall()
        receipts = c.execute("SELECT * FROM assistant_activity_receipts").fetchall()
    for row in requests:
        expected = support.request_view(row)
        for _ in range(2):
            if support.existing_request(row["owner_id"], row["idempotency_key"], row["text"]) != expected:
                raise ValueError("Restored intake receipt changed")
    replayed, unreconstructable = 0, 0
    for row in receipts:
        expected = json.loads(row["response_json"])
        with support.connect() as c:
            activity = c.execute("SELECT * FROM assistant_activities WHERE id=?", (expected["id"],)).fetchone()
            user = c.execute("SELECT * FROM support_users WHERE id=?", (row["owner_id"],)).fetchone()
        if activity is None or user is None:
            raise ValueError("Receipt has no activity or owner")
        base = {"request_id": activity["request_id"], "kind": activity["kind"],
                "parameters": json.loads(activity["parameters_json"])}
        # Match the stored request hash before replay; never guess a new request.
        candidates = []
        for confirmed in (False, True):
            payload = {**base, "confirmed": confirmed}
            candidates.append(payload)
            candidates.extend({**payload, "selection_source": value}
                              for value in (None, "MODEL_SUGGESTION", "USER_SELECTION"))
        payload = next((p for p in candidates if fingerprint(p) == row["request_hash"]), None)
        if payload is None:
            unreconstructable += 1
            continue
        for _ in range(2):
            if activities.execute(dict(user), row["idempotency_key"], payload) != expected:
                raise ValueError("Restored activity receipt changed")
        replayed += 1
    if database_inventory(database) != before:
        raise ValueError("Receipt replay changed restored data")
    return {"intakes_replayed": len(requests), "activities_replayed": replayed,
            "activity_payloads_unreconstructable": unreconstructable,
            "repetitions": 2, "data_unchanged": True, "inference_gateway_created": False}


def collect(source, workspace, release):
    source, workspace = Path(source).resolve(), Path(workspace).resolve()
    if workspace == source or workspace in source.parents:
        raise ValueError("Recovery workspace must not contain the source")
    workspace.mkdir(mode=0o700, parents=True, exist_ok=False)
    # Backups contain private sessions and user data, including temporary files.
    previous_umask = os.umask(0o077)
    try:
        start = datetime.now(UTC).isoformat()
        started = perf_counter()
        source_before = database_inventory(source)
        manifest = backup_database(source, workspace / "backup.db", release)
        backup_seconds = perf_counter() - started
        backup_finished = datetime.now(UTC).isoformat()
        restored = workspace / "restored.db"
        recovery = restore_database(workspace / "backup.db", restored)
        replay = replay_receipts(restored)
        if database_inventory(restored) != manifest["inventory"]:
            raise ValueError("Restored data differs after application checks")
        sessions = {}
        with sqlite3.connect(restored) as c:
            for table in ("support_sessions", "luma_oidc_sessions"):
                if table in manifest["inventory"]["tables"]:
                    total, active = c.execute(
                        f'SELECT count(*), coalesce(sum(expires_at > ?), 0) FROM "{table}"',
                        (time(),)).fetchone()
                    sessions[table] = {"total": total, "unexpired_at_check": active,
                                       "expired_at_check": total - active}
        source_after = database_inventory(source)
        report = {
            "schema": "luma-isolated-recovery-v1", "status": "passed",
            "started_at": start, "backup_finished_at": backup_finished,
            "completed_at": datetime.now(UTC).isoformat(),
            "release": release, "collector_sha256": sha256(__file__),
            "backup_sha256": manifest["sha256"], "inventory": manifest["inventory"],
            "backup_seconds": backup_seconds, "restore_seconds": recovery["restore_seconds"],
            "backup_age_at_restore_seconds": recovery["backup_age_seconds"],
            "source_content_unchanged_during_check": source_before == source_after,
            "source_access": "SQLite read-only URI; deploy with source mount read-only",
            "session_rows": sessions, "receipt_replay": replay,
            "limits": ["Database recovery only; not full service RTO or measured RPO",
                       "Session preservation does not prove browser authentication or extend expiry",
                       "Empty receipt tables are unexercised; ticket/operation receipts are content-verified only",
                       "No Cloud Storage, Airflow or whole-system recovery is exercised"],
        }
        atomic_json(workspace / "report.json", report)
        return report
    finally:
        os.umask(previous_umask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    report = collect(args.source, args.workspace, json.loads(args.release.read_text()))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
