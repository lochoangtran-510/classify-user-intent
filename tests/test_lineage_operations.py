"""Lineage integrity and core DB/inference observation semantics on disposable data."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from intent_mlops.bootstrap import build_container
from intent_mlops.config import PROJECT_ROOT
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.retraining.lineage import (
    event_lineage,
    record_candidate,
    record_deployment,
    register_snapshot,
)


@pytest.fixture
def core_container(tmp_path: Path):
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/ci_mock.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = {key: str(tmp_path / "runtime" / key) for key in cfg["paths"]}
    cfg["paths"]["database"] = str(tmp_path / "runtime" / "core.db")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return build_container(cfg_path)


def snapshot(tmp_path: Path, event, label: str, split: str = "train") -> Path:
    root = tmp_path / ("snapshot-" + split)
    root.mkdir(exist_ok=True)
    digests = {}
    for name in ("train", "replay", "validation"):
        raw = (
            json.dumps({"sample_id": event.event_id, "text": event.text, "label": label}) + "\n"
            if name == split
            else ""
        )
        (root / (name + ".jsonl")).write_text(raw, encoding="utf-8")
        digests[name + ".jsonl"] = hashlib.sha256(raw.encode()).hexdigest()
    (root / "promotion_data_manifest.json").write_text(
        json.dumps({"candidate_version": "candidate-fixture", "artifact_sha256": digests}),
        encoding="utf-8",
    )
    return root


def test_review_snapshot_candidate_deploy_retry_and_validation_are_distinct(
    core_container, tmp_path: Path
) -> None:
    repo = core_container.repository
    event = core_container.prediction_service.predict("Unknown request")
    with repo._connect() as c:
        if not c.execute("SELECT 1 FROM review_queue WHERE event_id=?", (event.event_id,)).fetchone():
            c.execute(
                "INSERT INTO review_queue (id,event_id,reason,created_at) VALUES ('review',?,'fixture',?)",
                (event.event_id, event.timestamp),
            )
    root = snapshot(tmp_path, event, "new_label")
    with pytest.raises(ValueError, match="completed review"):
        register_snapshot(repo, root)
    assert repo.complete_review(
        event.event_id,
        "new_label",
        datetime.now(UTC).isoformat(),
        review_result="NEW_INTENT",
        reviewed_by="reviewer",
    )
    sid = register_snapshot(repo, root)
    assert register_snapshot(repo, root) == sid
    valid = register_snapshot(repo, snapshot(tmp_path, event, "new_label", "validation"))
    assert valid != sid
    model = SimpleNamespace(run_id="fixture-run", version="2")
    record_candidate(repo, sid, model)
    record_candidate(repo, sid, model)
    with pytest.raises(ValueError, match="conflicts"):
        record_candidate(repo, valid, model)
    deployment = {
        "run_id": model.run_id,
        "model_version": model.version,
        "deployed_at": datetime.now(UTC).isoformat(),
    }
    record_deployment(repo, deployment, target="fixture-pointer")
    record_deployment(repo, deployment, target="fixture-pointer")
    record_deployment(
        repo,
        {**deployment, "deployed_at": "2099-01-01T00:00:00+00:00"},
        target="fixture-pointer",
        action="ROLLED_BACK",
    )
    with SQLiteRepository(repo.database_path)._connect() as c:
        lineage = event_lineage(c, event.event_id)
        train = next(s for s in lineage["snapshots"] if s["split"] == "train")
        validation = next(s for s in lineage["snapshots"] if s["split"] == "validation")
        assert train["training_member"] and not validation["training_member"]
        assert [d["action"] for d in train["candidates"][0]["deployments"]] == [
            "PROMOTED",
            "ROLLED_BACK",
        ]
        assert c.execute("SELECT COUNT(*) FROM lineage_candidates").fetchone()[0] == 1
        assert (
            c.execute(
                "SELECT predicted_intent FROM prediction_events WHERE id=?", (event.event_id,)
            ).fetchone()[0]
            == event.prediction.predicted_intent
        )
    (root / "train.jsonl").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        register_snapshot(repo, root)


def test_snapshot_rejects_wrong_label_and_keeps_membership_atomic(
    core_container, tmp_path: Path
) -> None:
    service = core_container.prediction_service
    event = service.predict("Unknown request")
    with service.repository._connect() as c:
        c.execute(
            "INSERT OR IGNORE INTO review_queue (id,event_id,reason,created_at) VALUES ('review',?,'fixture',?)",
            (event.event_id, event.timestamp),
        )
    service.repository.complete_review(event.event_id, "correct", datetime.now(UTC).isoformat())
    with pytest.raises(ValueError, match="completed review"):
        register_snapshot(service.repository, snapshot(tmp_path, event, "wrong"))
    with service.repository._connect() as c:
        assert c.execute("SELECT COUNT(*) FROM dataset_snapshots").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM dataset_membership").fetchone()[0] == 0


def test_metrics_count_actual_inference_failures_and_not_cached_retry(core_container) -> None:
    service = core_container.prediction_service
    service.predict("Show my meetings", idempotency_key="retry")
    service.predict("Show my meetings", idempotency_key="retry")
    service.gateway.predict = Mock(side_effect=RemoteInferenceError("private-upstream-text"))
    with pytest.raises(RemoteInferenceError):
        service.predict("Help", idempotency_key="error")
    reopened = SQLiteRepository(service.repository.database_path)
    with reopened._connect() as c:
        rows = [
            dict(r)
            for r in c.execute("SELECT outcome, SUM(count) AS cnt FROM inference_observations GROUP BY outcome")
        ]
    counts = {r["outcome"]: r["cnt"] for r in rows}
    assert counts == {"SUCCESS": 1, "ERROR": 1}
    with reopened._connect() as c, pytest.raises(sqlite3.OperationalError):
        c.execute("SELECT * FROM missing_table")
    assert any(r["errors"] == 1 for r in reopened.db_metrics.report()["sql_execute"])
