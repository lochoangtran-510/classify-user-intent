from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from intent_mlops.social_care.engine import SocialCareEngine
from pipelines.backup_social_care import (
    create_backup_bundle,
    restore_backup_bundle,
    verify_backup_bundle,
)


def test_social_care_and_mlflow_hot_wal_backup_verify_and_restore(tmp_path: Path) -> None:
    demo_db = tmp_path / "demo.db"
    mlflow_db = tmp_path / "mlflow.db"
    engine = SocialCareEngine(
        db_path=demo_db,
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=tmp_path / "mlartifacts",
        enable_modal_remote=False,
        enable_online_translation=False,
        prefer_fastembed=False,
    )
    engine.process_comment(text="What is my carry on luggage limit?", author_name="Backup Tester")
    engine.create_booking(
        customer_name="Backup Tester",
        kind="hotel",
        title="Da Nang Sea Hotel",
        price="1.500.000đ",
    )
    # Touch MLflow DB so it exists with tables
    engine.health()

    bundle = create_backup_bundle(
        output_root=tmp_path / "backups",
        demo_db=demo_db,
        mlflow_db=mlflow_db,
        tag="drill-01",
    )
    bundle_dir = Path(bundle["bundle_dir"])
    assert "social_care" in bundle["databases"]
    assert "mlflow" in bundle["databases"]
    assert bundle["databases"]["social_care"]["total_rows"] > 0

    verified = verify_backup_bundle(bundle_dir)
    assert verified["status"] == "passed"
    assert verified["databases"]["social_care"]["total_rows"] == bundle["databases"]["social_care"]["total_rows"]

    # Restore into an isolated target directory and confirm bookings survived 100%
    restored = restore_backup_bundle(bundle_dir, tmp_path / "restored")
    assert restored["status"] == "passed"
    with sqlite3.connect(restored["databases"]["social_care"]["target_path"]) as conn:
        count = conn.execute("SELECT COUNT(*) FROM bookings WHERE title = 'Da Nang Sea Hotel'").fetchone()[0]
        assert count == 1

    # Tampering with the backup file must fail SHA-256 verification loudly
    (bundle_dir / "social_care.db").write_bytes(b"corrupted-backup")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_backup_bundle(bundle_dir)
