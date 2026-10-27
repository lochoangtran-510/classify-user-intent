"""Lineage integrity, authorization and operational metric semantics on disposable data."""
import asyncio
import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from intent_mlops.assistant.telemetry import operational_report
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.retraining.lineage import (
    event_lineage,
    record_candidate,
    record_deployment,
    register_snapshot,
)
from tests.test_assistant import execute
from tests.test_support_portal import app as app_fixture
from tests.test_support_portal import intake, login, ticket

app = app_fixture


def snapshot(tmp_path, event, label, split="train"):
    root = tmp_path / ("snapshot-" + split)
    root.mkdir(exist_ok=True)
    digests = {}
    for name in ("train", "replay", "validation"):
        raw = json.dumps({"sample_id": event.event_id, "text": event.text, "label": label}) + "\n" if name == split else ""
        (root / (name + ".jsonl")).write_text(raw)
        digests[name + ".jsonl"] = hashlib.sha256(raw.encode()).hexdigest()
    (root / "promotion_data_manifest.json").write_text(json.dumps({"candidate_version": "candidate-fixture", "artifact_sha256": digests}))
    return root


def test_review_snapshot_candidate_deploy_retry_and_validation_are_distinct(app, tmp_path):
    repo = app.state.container.repository
    event = app.state.container.prediction_service.predict("Unknown request")
    # Ensure a review exists even if mock labels this known.
    with repo._connect() as c:
        if not c.execute("SELECT 1 FROM review_queue WHERE event_id=?", (event.event_id,)).fetchone():
            c.execute("INSERT INTO review_queue (id,event_id,reason,created_at) VALUES ('review',?,'fixture',?)", (event.event_id, event.timestamp))
    root = snapshot(tmp_path, event, "new_label")
    with pytest.raises(ValueError, match="completed review"):
        register_snapshot(repo, root)
    assert repo.complete_review(event.event_id, "new_label", datetime.now(UTC).isoformat(), review_result="NEW_INTENT", reviewed_by="reviewer")
    sid = register_snapshot(repo, root)
    assert register_snapshot(repo, root) == sid
    valid = register_snapshot(repo, snapshot(tmp_path, event, "new_label", "validation"))
    assert valid != sid
    model = SimpleNamespace(run_id="fixture-run", version="2")
    record_candidate(repo, sid, model)
    record_candidate(repo, sid, model)
    with pytest.raises(ValueError, match="conflicts"):
        record_candidate(repo, valid, model)
    deployment = {"run_id": model.run_id, "model_version": model.version, "deployed_at": datetime.now(UTC).isoformat()}
    record_deployment(repo, deployment, target="fixture-pointer")
    record_deployment(repo, deployment, target="fixture-pointer")
    record_deployment(repo, {**deployment, "deployed_at": "2099-01-01T00:00:00+00:00"}, target="fixture-pointer", action="ROLLED_BACK")
    # Reopen DB: all links survive, prediction stays untouched.
    with SQLiteRepository(repo.database_path)._connect() as c:
        lineage = event_lineage(c, event.event_id)
        train = next(s for s in lineage["snapshots"] if s["split"] == "train")
        validation = next(s for s in lineage["snapshots"] if s["split"] == "validation")
        assert train["training_member"] and not validation["training_member"]
        assert [d["action"] for d in train["candidates"][0]["deployments"]] == ["PROMOTED", "ROLLED_BACK"]
        assert c.execute("SELECT COUNT(*) FROM lineage_candidates").fetchone()[0] == 1
        assert c.execute("SELECT predicted_intent FROM prediction_events WHERE id=?", (event.event_id,)).fetchone()[0] == event.prediction.predicted_intent
    (root / "train.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        register_snapshot(repo, root)


def test_snapshot_rejects_wrong_label_and_keeps_membership_atomic(app, tmp_path):
    service = app.state.container.prediction_service
    event = service.predict("Unknown request")
    with service.repository._connect() as c:
        c.execute("INSERT OR IGNORE INTO review_queue (id,event_id,reason,created_at) VALUES ('review',?,'fixture',?)", (event.event_id, event.timestamp))
    service.repository.complete_review(event.event_id, "correct", datetime.now(UTC).isoformat())
    with pytest.raises(ValueError, match="completed review"):
        register_snapshot(service.repository, snapshot(tmp_path, event, "wrong"))
    with service.repository._connect() as c:
        assert c.execute("SELECT COUNT(*) FROM dataset_snapshots").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM dataset_membership").fetchone()[0] == 0


def test_metrics_count_actual_inference_failures_and_not_cached_retry(app):
    service = app.state.container.prediction_service
    service.predict("Show my meetings", idempotency_key="retry")
    service.predict("Show my meetings", idempotency_key="retry")
    service.gateway.predict = Mock(side_effect=RemoteInferenceError("private-upstream-text"))
    with pytest.raises(RemoteInferenceError):
        service.predict("Help", idempotency_key="error")
    reopened = SQLiteRepository(service.repository.database_path)
    report = operational_report(reopened)
    counts = {r["outcome"]: r["count"] for r in report["inference"]["histogram"]}
    assert counts == {"SUCCESS": 1, "ERROR": 1}
    assert "private-upstream-text" not in json.dumps(report)
    assert report["database"]["file_bytes"] > 0
    assert all(d["completion_rate"] is None for d in report["business"])
    with reopened._connect() as c, pytest.raises(sqlite3.OperationalError):
        c.execute("SELECT * FROM missing_table")
    assert any(r["errors"] == 1 for r in reopened.db_metrics.report()["sql_execute"])


def test_operations_and_staff_lineage_are_scoped_and_retry_does_not_inflate_business(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            req = (await intake(client, auth, "Show my meetings")).json()
            result = await execute(client, auth, req["id"], "pto_balance")
            assert result.status_code == 200, result.text
            await execute(client, auth, req["id"], "pto_balance")
            assert (await client.get("/assistant/api/operations", headers=auth)).status_code == 403
            agent = await login(client, "agent-mai")
            detail = (await client.get("/assistant/api/activities/" + result.json()["id"], headers=agent)).json()
            assert detail["lineage"]["status"] == "NO_RECORDED_MEMBERSHIP"
            assert (await client.get("/assistant/api/operations", headers=agent)).status_code == 403
            other = await login(client, "customer-minh")
            assert (await client.get("/assistant/api/activities/" + result.json()["id"], headers=other)).status_code == 404
            owner_view = (await client.get("/assistant/api/activities/" + result.json()["id"], headers=auth)).json()
            assert "lineage" not in owner_view
            auth = await login(client)
            app.state.container.prediction_service.gateway.predict = Mock(side_effect=RemoteInferenceError("offline"))
            req = (await intake(client, auth, "Please help", "manual")).json()
            assert (await ticket(client, auth, req["id"], flow="manual", card_id=None)).status_code == 200
            operator = await login(client, "operator-demo")
            report = await client.get("/assistant/api/operations", headers=operator)
            assert report.status_code == 200, report.text
            metrics = report.json()["metrics"]
            work = next(d for d in metrics["business"] if d["domain"] == "work")
            unknown = next(d for d in metrics["business"] if d["domain"] == "unassigned")
            assert work["requests"] == work["completed"] == work["reselected"] == 1
            assert work["completion_rate"] == work["reselection_rate"] == 1
            assert unknown["staff_rate"] == 1 and unknown["pending"] == 1
            assert unknown["completion_rate"] == 0
            assert metrics["review"]["pending"] >= 1
            assert "Show my meetings" not in json.dumps(metrics)
    asyncio.run(run())
