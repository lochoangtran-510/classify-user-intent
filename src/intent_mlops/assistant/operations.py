"""CPU-only readiness, immutable release metadata and SQLite recovery checks."""
import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from intent_mlops.assistant.catalog import CATALOG


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(data, stream, sort_keys=True, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def compatibility(container):
    settings = container.settings.model
    if os.environ.get("LUMA_INFERENCE_ENABLED", "1") == "0":
        return {"status": "degraded", "mode": settings.backend, "reason": "INFERENCE_DISABLED"}
    if getattr(container.prediction_service.gateway, "configuration_unavailable", False):
        return {"status": "degraded", "mode": settings.backend, "reason": "RUNTIME_CONFIGURATION_UNAVAILABLE"}
    if settings.backend == "mock":
        return {"status": "ready", "mode": "mock", "reason": "MOCK_NOT_CHAMPION"}
    manifest = settings.serving_manifest
    try:
        if manifest is None or not manifest.is_file():
            raise ValueError("MANIFEST_MISSING")
        digest = sha256(manifest)
        expected = os.environ.get("LUMA_MODEL_MANIFEST_SHA256")
        if not expected or digest != expected:
            raise ValueError("MANIFEST_CHECKSUM_MISMATCH")
        data = json.loads(manifest.read_text())
        if data["model_version"] != settings.version or data["schema_version"] != settings.schema_version:
            raise ValueError("MODEL_SCHEMA_MISMATCH")
        if data["model_version"] != CATALOG["reference_model_version"]:
            raise ValueError("MODEL_CATALOG_MISMATCH")
        if set(data["intent_to_domain"]) != set(CATALOG["intent_to_domain"]):
            raise ValueError("LABEL_CATALOG_MISMATCH")
        if data.get("threshold") != container.settings.monitoring.ood_threshold:
            raise ValueError("THRESHOLD_MISMATCH")
        return {"status": "ready", "mode": settings.backend, "manifest_sha256": digest}
    except (ValueError, KeyError, OSError, TypeError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) and str(exc).isupper() else "INVALID_MANIFEST"
        return {"status": "degraded", "mode": settings.backend, "reason": reason}


def readiness(container, *, inference_failure=False):
    storage = "ready"
    try:
        uri = container.repository.database_path.resolve().as_uri() + "?mode=rw"
        with sqlite3.connect(uri, uri=True, timeout=1) as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("UPDATE support_requests SET id=id WHERE 0")
            c.rollback()
    except sqlite3.Error:
        storage = "unavailable"
    model = compatibility(container)
    if inference_failure and model["status"] == "ready":
        model = {**model, "status": "degraded", "reason": "LAST_INFERENCE_FAILED"}
    return {"status": "ready" if storage == "ready" else "unavailable", "storage": storage,
            "manual": storage == "ready", "inference": model}


def release_metadata(container, config_path, *, commit, image_digest):
    from intent_mlops.config import PROJECT_ROOT
    return {"schema": "luma-release-v1", "created_at": datetime.now(UTC).isoformat(),
            "commit": commit, "image_digest": image_digest, "config_sha256": sha256(config_path),
            "catalog_version": CATALOG["version"],
            "catalog_sha256": sha256(PROJECT_ROOT / "configs/assistant_capabilities_v1.json"),
            "model_version": container.settings.model.version, "schema_version": container.settings.model.schema_version,
            "manifest_sha256": sha256(container.settings.model.serving_manifest) if container.settings.model.serving_manifest else None,
            "runtime": container.settings.model.backend}


def database_inventory(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as c:
        if c.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or c.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Backup database integrity or relationships failed")
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        inventory = {}
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            rows = sorted(json.dumps(row, default=lambda b: b.hex(), sort_keys=True) for row in c.execute(f"SELECT * FROM {quoted}"))
            inventory[table] = {"count": len(rows), "content_sha256": hashlib.sha256("\n".join(rows).encode()).hexdigest()}
        return {"schema_version": c.execute("PRAGMA user_version").fetchone()[0], "tables": inventory}


def backup_database(source, destination, release):
    """SQLite backup API includes committed WAL; the source is opened read-only."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise ValueError("Backup destination must be new")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=destination.parent, prefix=".backup-")
    os.close(descriptor)
    try:
        with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(temporary) as dst:
            src.backup(dst)
        inventory = database_inventory(temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    manifest = {"schema": "luma-backup-v1", "created_at": datetime.now(UTC).isoformat(),
                "sha256": sha256(destination), "inventory": inventory, "release": release}
    atomic_json(str(destination) + ".json", manifest)
    return manifest


def restore_database(backup, destination):
    started = perf_counter()
    backup, destination = Path(backup).resolve(), Path(destination).resolve()
    manifest = json.loads(Path(str(backup) + ".json").read_text())
    if sha256(backup) != manifest["sha256"]:
        raise ValueError("Backup checksum mismatch")
    if destination.exists() or destination == backup:
        raise ValueError("Restore requires an empty destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Copy via backup API; never overwrite an existing/live database.
    descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    with sqlite3.connect(backup.as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(destination) as dst:
        src.backup(dst)
    if database_inventory(destination) != manifest["inventory"]:
        raise ValueError("Restore content/relationship verification failed")
    return {"status": "passed", "backup_sha256": manifest["sha256"],
            "restore_seconds": perf_counter() - started,
            "backup_age_seconds": (datetime.now(UTC) - datetime.fromisoformat(manifest["created_at"])).total_seconds(),
            "inventory": manifest["inventory"], "release": manifest["release"]}
