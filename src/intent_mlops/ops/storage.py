"""Core file integrity (SHA-256), atomic JSON writes, and SQLite WAL hot backup/restore."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".partial-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        directory_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def database_inventory(path: str | Path) -> dict[str, Any]:
    """Verify SQLite integrity & foreign keys and hash every table's rows deterministically."""
    resolved = Path(path).resolve()
    with sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        if integrity != "ok" or fk_errors:
            raise ValueError(
                f"Backup database integrity or relationships failed: integrity={integrity}, fk={len(fk_errors)}"
            )
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        inventory: dict[str, dict[str, Any]] = {}
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            rows = sorted(
                json.dumps(row, default=lambda b: b.hex(), sort_keys=True)
                for row in conn.execute(f"SELECT * FROM {quoted}")
            )
            inventory[table] = {
                "count": len(rows),
                "content_sha256": hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest(),
            }
        return {
            "schema_version": conn.execute("PRAGMA user_version").fetchone()[0],
            "tables": inventory,
        }


def backup_database(
    source: str | Path,
    destination: str | Path,
    release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hot online SQLite backup (includes committed WAL) with SHA-256 & table inventory manifest."""
    src_path, dst_path = Path(source).resolve(), Path(destination).resolve()
    if src_path == dst_path or dst_path.exists():
        raise ValueError("Backup destination must be a new path")
    if not src_path.is_file():
        raise FileNotFoundError(f"Source database does not exist: {src_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=dst_path.parent, prefix=".backup-")
    os.close(descriptor)
    try:
        with (
            sqlite3.connect(src_path.as_uri() + "?mode=ro", uri=True, timeout=15.0) as src,
            sqlite3.connect(temporary) as dst,
        ):
            src.backup(dst)
        inventory = database_inventory(temporary)
        os.replace(temporary, dst_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    manifest = {
        "schema": "intent-mlops-backup-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "source_name": src_path.name,
        "sha256": sha256(dst_path),
        "file_bytes": dst_path.stat().st_size,
        "inventory": inventory,
        "release": release or {},
    }
    atomic_json(str(dst_path) + ".json", manifest)
    return manifest


def restore_database(
    backup: str | Path,
    destination: str | Path,
) -> dict[str, Any]:
    """Restore a SHA-256 verified SQLite backup to an empty path and verify exact row parity."""
    started = perf_counter()
    backup_path, dst_path = Path(backup).resolve(), Path(destination).resolve()
    manifest_path = Path(str(backup_path) + ".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(backup_path) != manifest["sha256"]:
        raise ValueError("Backup checksum mismatch")
    if dst_path.exists() or dst_path == backup_path:
        raise ValueError("Restore requires an empty destination path")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(dst_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    with (
        sqlite3.connect(backup_path.as_uri() + "?mode=ro", uri=True) as src,
        sqlite3.connect(dst_path) as dst,
    ):
        src.backup(dst)
    if database_inventory(dst_path) != manifest["inventory"]:
        raise ValueError("Restore content/relationship verification failed")
    return {
        "status": "passed",
        "backup_sha256": manifest["sha256"],
        "restore_seconds": round(perf_counter() - started, 4),
        "backup_age_seconds": round(
            (datetime.now(UTC) - datetime.fromisoformat(manifest["created_at"])).total_seconds(),
            2,
        ),
        "inventory": manifest["inventory"],
        "release": manifest.get("release", {}),
    }
