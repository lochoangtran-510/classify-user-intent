"""Hot SQLite WAL backup, SHA-256 verification, and restore CLI for Social Care & MLflow DBs.

Usage:
  # Create a timestamped hot WAL backup bundle (demo.db + mlflow.db) with SHA-256 manifests:
  .venv/bin/python -m pipelines.backup_social_care backup

  # Verify a backup bundle by performing an isolated dry-run restore + row/FK/SHA-256 check:
  .venv/bin/python -m pipelines.backup_social_care verify --bundle runtime/social_care/backups/<ts>

  # Restore a verified backup bundle into an empty target directory:
  .venv/bin/python -m pipelines.backup_social_care restore --bundle <dir> --target-dir <empty-dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from intent_mlops.ops.storage import atomic_json, backup_database, restore_database, sha256

DEFAULT_DEMO_DB = PROJECT_ROOT / "runtime" / "social_care" / "demo.db"
DEFAULT_MLFLOW_DB = PROJECT_ROOT / "runtime" / "mlflow.db"
DEFAULT_BACKUP_ROOT = PROJECT_ROOT / "runtime" / "social_care" / "backups"


def create_backup_bundle(
    *,
    output_root: Path = DEFAULT_BACKUP_ROOT,
    demo_db: Path = DEFAULT_DEMO_DB,
    mlflow_db: Path | None = DEFAULT_MLFLOW_DB,
    tag: str | None = None,
) -> dict[str, Any]:
    """Create a hot WAL backup bundle for Social Care demo.db (and optional mlflow.db)."""
    stamp = tag or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    bundle_dir = (output_root / stamp).resolve()
    if bundle_dir.exists():
        raise ValueError(f"Backup bundle directory already exists: {bundle_dir}")
    bundle_dir.mkdir(parents=True, exist_ok=True)

    databases: dict[str, dict[str, Any]] = {}
    targets: list[tuple[str, Path]] = [("social_care", demo_db)]
    if mlflow_db is not None and mlflow_db.is_file():
        targets.append(("mlflow", mlflow_db))

    for key, src_path in targets:
        dst_path = bundle_dir / f"{key}.db"
        manifest = backup_database(
            src_path,
            dst_path,
            release={"component": key, "source_path": str(src_path.resolve())},
        )
        databases[key] = {
            "file": dst_path.name,
            "manifest_file": f"{dst_path.name}.json",
            "sha256": manifest["sha256"],
            "manifest_sha256": sha256(str(dst_path) + ".json"),
            "file_bytes": manifest["file_bytes"],
            "table_count": len(manifest["inventory"]["tables"]),
            "total_rows": sum(t["count"] for t in manifest["inventory"]["tables"].values()),
        }

    bundle_manifest = {
        "schema": "social-care-backup-bundle-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "bundle_dir": str(bundle_dir),
        "databases": databases,
    }
    atomic_json(bundle_dir / "bundle_manifest.json", bundle_manifest)
    return bundle_manifest


def verify_backup_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Dry-run restore every database in a bundle into a temp directory and verify exact parity."""
    resolved = bundle_dir.resolve()
    manifest_path = resolved / "bundle_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle_manifest.json in {resolved}")
    bundle_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="social-care-verify-") as tmp:
        tmp_root = Path(tmp)
        for key, entry in bundle_manifest["databases"].items():
            db_file = resolved / entry["file"]
            if sha256(db_file) != entry["sha256"]:
                raise ValueError(f"Bundle checksum mismatch for {key}")
            if sha256(resolved / entry["manifest_file"]) != entry["manifest_sha256"]:
                raise ValueError(f"Manifest checksum mismatch for {key}")
            restore_res = restore_database(db_file, tmp_root / entry["file"])
            results[key] = {
                "status": restore_res["status"],
                "sha256": restore_res["backup_sha256"],
                "restore_seconds": restore_res["restore_seconds"],
                "table_count": len(restore_res["inventory"]["tables"]),
                "total_rows": sum(t["count"] for t in restore_res["inventory"]["tables"].values()),
            }
    return {
        "status": "passed",
        "bundle_dir": str(resolved),
        "verified_at": datetime.now(UTC).isoformat(),
        "databases": results,
    }


def restore_backup_bundle(bundle_dir: Path, target_dir: Path) -> dict[str, Any]:
    """Restore every database in a verified bundle into an empty target directory."""
    resolved = bundle_dir.resolve()
    dst_root = target_dir.resolve()
    manifest_path = resolved / "bundle_manifest.json"
    bundle_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dst_root.mkdir(parents=True, exist_ok=True)
    restored: dict[str, Any] = {}
    for key, entry in bundle_manifest["databases"].items():
        db_file = resolved / entry["file"]
        dst_file = dst_root / entry["file"]
        res = restore_database(db_file, dst_file)
        restored[key] = {
            "target_path": str(dst_file),
            "sha256": res["backup_sha256"],
            "restore_seconds": res["restore_seconds"],
            "total_rows": sum(t["count"] for t in res["inventory"]["tables"].values()),
        }
    return {
        "status": "passed",
        "bundle_dir": str(resolved),
        "target_dir": str(dst_root),
        "databases": restored,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Hot SQLite WAL backup & SHA-256 restore drill.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bak = sub.add_parser("backup", help="Create a hot WAL backup bundle")
    p_bak.add_argument("--output-dir", type=Path, default=DEFAULT_BACKUP_ROOT)
    p_bak.add_argument("--demo-db", type=Path, default=DEFAULT_DEMO_DB)
    p_bak.add_argument("--mlflow-db", type=Path, default=DEFAULT_MLFLOW_DB)
    p_bak.add_argument("--skip-mlflow", action="store_true")
    p_bak.add_argument("--tag", default=None)

    p_ver = sub.add_parser("verify", help="Verify backup bundle via isolated dry-run restore")
    p_ver.add_argument("--bundle", type=Path, required=True)

    p_res = sub.add_parser("restore", help="Restore backup bundle to an empty directory")
    p_res.add_argument("--bundle", type=Path, required=True)
    p_res.add_argument("--target-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "backup":
        out = create_backup_bundle(
            output_root=args.output_dir,
            demo_db=args.demo_db,
            mlflow_db=None if args.skip_mlflow else args.mlflow_db,
            tag=args.tag,
        )
    elif args.command == "verify":
        out = verify_backup_bundle(args.bundle)
    else:
        out = restore_backup_bundle(args.bundle, args.target_dir)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
