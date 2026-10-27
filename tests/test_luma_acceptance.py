"""Specification acceptance invariants using disposable CPU/mock databases only."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from time import time
from unittest.mock import Mock

import httpx
import pytest
import yaml

from apps.api.main import create_app
from apps.assistant.main import create_assistant_app
from intent_mlops.assistant.catalog import CATALOG
from intent_mlops.assistant.operations import (
    backup_database,
    compatibility,
    database_inventory,
    readiness,
    restore_database,
    sha256,
)
from intent_mlops.assistant.security import IdentityGateway
from intent_mlops.idempotency import PredictionInProgress
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.support.store import SupportError
from tests.test_assistant import execute
from tests.test_support_portal import app as app_fixture
from tests.test_support_portal import intake, login, ticket

app = app_fixture


def test_errors_trace_readiness_and_manual_fallback(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            unauth = await client.get("/assistant/api/activities", headers={"X-Request-ID": "trace-acceptance"})
            assert unauth.status_code == 401
            assert unauth.json()["request_id"] == unauth.headers["x-request-id"] == "trace-acceptance"
            assert unauth.json()["code"] == "UNAUTHENTICATED"
            auth = await login(client)
            bad = await client.post("/assistant/api/requests", headers=auth, json={"text": "secret", "owner_id": "other"})
            assert bad.status_code == 422 and "secret" not in bad.text
            huge = await client.post("/assistant/api/requests", headers=auth, content=b"x" * 65537)
            assert huge.status_code == 413 and huge.json()["code"] == "PAYLOAD_TOO_LARGE"
            model = app.state.container.prediction_service.gateway
            model.predict = Mock(side_effect=RemoteInferenceError("secret upstream details"))
            request = (await intake(client, auth, "Please help", "unavailable")).json()
            assert request["routing"]["kind"] == "UNAVAILABLE"
            ready = (await client.get("/ready")).json()
            assert ready["manual"] and ready["inference"]["status"] == "degraded"
            assert model.predict.call_count == 1  # Health probes never infer.
            with app.state.support_store.connect() as c:
                row = c.execute("SELECT event_id FROM support_requests WHERE id=?", (request["id"],)).fetchone()
                assert row[0] is None
                assert c.execute("SELECT correlation_id FROM assistant_request_traces WHERE request_id=?", (request["id"],)).fetchone()
            assert (await ticket(client, auth, request["id"], flow="manual", card_id=None)).status_code == 200
    asyncio.run(run())


def test_quota_and_persisted_inflight_claims_do_not_reinfer(app):
    store = app.state.support_store
    actor = "customer-linh"
    first = store.claim_intake(actor, "same", "message")
    with pytest.raises(PredictionInProgress):
        store.claim_intake(actor, "same", "message")
    second = store.claim_intake(actor, "second", "message")
    with pytest.raises(SupportError) as limit:
        store.claim_intake(actor, "third", "message")
    assert limit.value.status == 429
    store.release_intake(actor, "same", "wrong-owner")
    with pytest.raises(PredictionInProgress):
        store.claim_intake(actor, "same", "message")
    store.release_intake(actor, "same", first)
    store.release_intake(actor, "second", second)
    with store.connect(write=True) as c:
        c.execute("UPDATE assistant_intake_attempts SET created_at=?", (time() - 70,))
    claim = store.claim_intake(actor, "retry", "message", per_minute=1)
    store.release_intake(actor, "retry", claim)
    claim = store.claim_intake(actor, "retry", "message", per_minute=1)
    store.release_intake(actor, "retry", claim)
    with pytest.raises(SupportError):
        store.claim_intake(actor, "new", "message", per_minute=1)
    # Restart sees the same durable quota and keys.
    reopened = type(store)(store.repository)
    with pytest.raises(SupportError):
        reopened.claim_intake(actor, "new", "message", per_minute=1)


def test_feedback_lost_response_has_one_proposal_and_preserves_lineage(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            request = (await intake(client, auth, "Show my meetings")).json()
            result = (await execute(client, auth, request["id"], "meeting_schedule")).json()
            agent = await login(client, "agent-mai")
            path = f"/assistant/api/activities/{result['id']}/feedback"
            headers = {**agent, "Idempotency-Key": "proposal-one"}
            payload = {"intent": "pto_balance", "reason": "Confirmed by user"}
            first = await client.post(path, headers=headers, json=payload)
            assert first.status_code == 200
            assert (await client.post(path, headers=headers, json=payload)).json() == first.json()
            conflict = await client.post(path, headers=headers, json={**payload, "intent": "pto_request"})
            assert conflict.status_code == 409 and conflict.json()["code"] == "IDEMPOTENCY_CONFLICT"
            with app.state.support_store.connect() as c:
                assert c.execute("SELECT COUNT(*) FROM assistant_activity_feedback").fetchone()[0] == 1
                event_id = c.execute("SELECT event_id FROM support_requests WHERE id=?", (request["id"],)).fetchone()[0]
            repository = app.state.container.repository
            assert repository.complete_review(event_id, "pto_balance", datetime.now(UTC).isoformat(),
                                              review_result="EXISTING_INTENT", reviewed_by="reviewer-test")
            current = (await client.get(path.removesuffix("/feedback"), headers=agent)).json()
            assert current["kind"] == "meeting_schedule" and current["result"] == result["result"]
            assert current["prediction"]["prediction"]["predicted_intent"] == "meeting_schedule"
            assert current["feedback"][0]["status"] == "REVIEWED"
            assert first.json()["proposal"]["status"] == "PENDING_REVIEW"
    asyncio.run(run())


def test_keyset_pages_over_100_items_are_scoped_filtered_and_stable(app):
    store, activities = app.state.support_store, app.state.activity_store
    actor = {"id": "customer-linh", "role": "CUSTOMER"}
    for i in range(105):
        request = store.save_request(actor["id"], f"request-{i}", f"meeting {i}", {
            "version": CATALOG["version"], "kind": "SUPPORTED", "flow": "meeting_schedule"})
        activities.execute(actor, f"action-{i}", {"request_id": request["id"], "kind": "meeting_schedule", "parameters": {}, "confirmed": False})
    other = {"id": "customer-minh", "role": "CUSTOMER"}
    first = activities.list(actor, limit=17)
    assert first["total"] == 105 and first["next_cursor"]
    seen = [row["id"] for row in first["items"]]
    cursor = first["next_cursor"]
    with pytest.raises(SupportError):
        activities.list(other, limit=17, cursor=cursor)
    assert activities.list(other, limit=17)["total"] == 0
    while cursor:
        page = activities.list(actor, limit=17, cursor=cursor)
        seen += [row["id"] for row in page["items"]]
        cursor = page["next_cursor"]
    assert len(seen) == len(set(seen)) == 105
    assert activities.list(actor, limit=17, query="meeting 104")["total"] == 1
    assert activities.list(actor, limit=17, query="%")["total"] == 0
    assert activities.list({"id": "operator", "role": "OPERATOR", "scopes": ["operations:read"]}, limit=17)["total"] == 0


def test_selection_and_receipt_commit_together_and_twenty_retries_are_unique(app):
    store, activities = app.state.support_store, app.state.activity_store
    actor = {"id": "customer-linh", "role": "CUSTOMER"}
    request = store.save_request(actor["id"], "request", "Select reminder", {"kind": "SUPPORTED", "flow": "meeting_schedule", "version": CATALOG["version"]})
    payload = {"request_id": request["id"], "kind": "reminder", "parameters": {
        "title": "Dentist", "due_at": "2099-11-01T09:00:00+07:00"}, "confirmed": True, "selection_source": "USER_SELECTION"}
    with ThreadPoolExecutor(max_workers=20) as pool:
        receipts = list(pool.map(lambda _: activities.execute(actor, "same-action", payload), range(20)))
    assert all(receipt == receipts[0] for receipt in receipts)
    assert receipts[0]["selection"] == {"suggested_handler": "meeting_schedule", "selected_handler": "reminder", "source": "USER_SELECTION", "catalog_version": CATALOG["version"]}
    activities.cancel(actor, receipts[0]["id"], 1)
    assert activities.execute(actor, "same-action", payload) == receipts[0]
    with store.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM assistant_selections").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM assistant_activity_receipts").fetchone()[0] == 1


def test_backup_includes_wal_receipts_relationships_and_refuses_overwrite(app, tmp_path):
    source = app.state.container.repository.database_path
    before = database_inventory(source)
    backup, restored = tmp_path / "backup.db", tmp_path / "restored.db"
    backup_database(source, backup, {"commit": "fixture", "model": "mock"})
    report = restore_database(backup, restored)
    assert report["status"] == "passed" and database_inventory(restored) == before
    assert database_inventory(source) == before
    with pytest.raises(ValueError, match="empty"):
        restore_database(backup, source)
    with backup.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        restore_database(backup, tmp_path / "bad.db")


def test_booking_rejects_past_time_today(app):
    from intent_mlops.assistant.activities import ZONE
    actor = {"id": "customer-linh", "role": "CUSTOMER"}
    with app.state.support_store.connect(write=True) as c, pytest.raises(SupportError) as invalid:
        app.state.activity_store.perform(c, actor, "restaurant_reservation", {"restaurant_id": "restaurant-moc", "date": datetime.now(ZONE).date().isoformat(), "time": "00:00", "guests": 2})
    assert invalid.value.status == 422


def test_real_catalog_requires_pinned_matching_manifest_and_no_gpu(app, tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    model = replace(app.state.container.settings.model, backend="modal_prototype", version=CATALOG["reference_model_version"], serving_manifest=manifest)
    container = replace(app.state.container, settings=replace(app.state.container.settings, model=model))
    data = {"model_version": model.version, "schema_version": model.schema_version, "intent_to_domain": CATALOG["intent_to_domain"], "threshold": container.settings.monitoring.ood_threshold}
    manifest.write_text(json.dumps(data))
    assert compatibility(container)["status"] == "degraded"
    monkeypatch.setenv("LUMA_MODEL_MANIFEST_SHA256", sha256(manifest))
    assert compatibility(container)["status"] == "ready"
    data["intent_to_domain"] = {"unknown_label": "work"}
    manifest.write_text(json.dumps(data))
    monkeypatch.setenv("LUMA_MODEL_MANIFEST_SHA256", sha256(manifest))
    assert compatibility(container)["reason"] == "LABEL_CATALOG_MISMATCH"
    with sqlite3.connect(container.repository.database_path) as c:
        c.execute("DROP TABLE support_requests")
    assert readiness(container)["status"] == "unavailable"


@pytest.fixture
def gateway_config(tmp_path, monkeypatch, app):
    config = {"public_origin": "https://test", "introspection_url": "https://identity.example/introspect", "issuer": "https://identity.example",
              "audience": "luma", "client_id": "luma-api", "client_secret_env": "LUMA_TEST_IDENTITY_SECRET",
              "principals": {
                  "customer": {"id": "customer-linh", "display_name": "Customer", "role": "CUSTOMER", "scopes": []},
                  "agent": {"id": "agent-mai", "display_name": "Agent", "role": "AGENT", "scopes": ["tickets:read", "tickets:write", "activities:read", "labels:propose"], "departments": ["CARD_SUPPORT"], "owners": ["customer-minh"]},
                  "reviewer": {"id": "reviewer", "display_name": "Reviewer", "role": "REVIEWER", "scopes": ["reviews:read", "reviews:write"]},
                  "operator": {"id": "operator", "display_name": "Operator", "role": "OPERATOR", "scopes": ["operations:read", "stream:read"]},
              }}
    path = tmp_path / "identity.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv("LUMA_GATEWAY_CONFIG", str(path))
    monkeypatch.setenv("LUMA_TEST_IDENTITY_SECRET", "fixture-secret")
    settings = yaml.safe_load((tmp_path / "config.yaml").read_text())
    settings["app"]["environment"] = "staging"
    config_path = tmp_path / "staging.yaml"
    config_path.write_text(yaml.safe_dump(settings))
    return config, config_path


def introspector(request):
    from urllib.parse import parse_qs
    token = parse_qs(request.content.decode())["token"][0]
    return httpx.Response(200, json={"active": token != "revoked", "sub": token, "iss": "https://identity.example", "aud": "luma", "exp": time() + 60, "role": "OPERATOR"})


def test_staging_blocks_demo_and_enforces_server_scopes_on_both_apis(gateway_config):
    _, path = gateway_config
    assistant, core = create_assistant_app(path, demo_login=True), create_app(str(path), enable_stream=False)
    for target in (assistant, core):
        target.state.identity_gateway.http_transport = httpx.MockTransport(introspector)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=assistant), base_url="https://test") as client:
            assert (await client.post("/assistant/api/demo/login", json={"profile_id": "agent-mai"})).status_code == 404
            assert (await client.get("/assistant/api/me", headers={"X-User": "operator"})).status_code == 401
            assert (await client.get("/assistant/api/me", headers={"Authorization": "Bearer revoked"})).status_code == 401
            me = await client.get("/assistant/api/me", headers={"Authorization": "Bearer customer"})
            assert me.json()["user"]["role"] == "CUSTOMER"  # Ignore provider role claim.
            assert (await client.get("/assistant/api/operations", headers={"Authorization": "Bearer agent"})).status_code == 403
            assert (await client.get("/assistant/api/operations", headers={"Authorization": "Bearer operator"})).status_code == 200
            assert (await client.get("/health")).json() == {"status": "ok"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=core), base_url="https://test") as client:
            for path in ("/events", "/models", "/reviews", "/stream/status", "/openapi.json"):
                assert (await client.get(path)).status_code == 401
            assert (await client.get("/events", headers={"Authorization": "Bearer operator"})).status_code == 403
            assert (await client.get("/reviews", headers={"Authorization": "Bearer reviewer"})).status_code == 200
            assert (await client.get("/reviews", headers={"Authorization": "Bearer agent"})).status_code == 403
            assert (await client.get("/stream/status", headers={"Authorization": "Bearer operator"})).status_code == 200
    asyncio.run(run())


@pytest.mark.parametrize("change", [{"exp": 0}, {"active": False}, {"iss": "wrong"}, {"aud": "wrong"}, {"exp": "2099"}])
def test_gateway_rejects_invalid_claims(gateway_config, change):
    config, _ = gateway_config
    gateway = IdentityGateway(config)
    gateway.http_transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"active": True, "sub": "agent", "iss": config["issuer"], "aud": "luma", "exp": time() + 60, **change}))
    with pytest.raises(SupportError) as invalid:
        asyncio.run(gateway.authenticate("agent"))
    assert invalid.value.status == 401


def test_scopes_apply_to_list_detail_and_mutation(app):
    store = app.state.support_store
    owner = {"id": "customer-linh", "role": "CUSTOMER"}
    req = store.save_request(owner["id"], "manual", "Need help", {"kind": "UNAVAILABLE", "flow": "manual", "version": CATALOG["version"]})
    created = store.create_ticket(owner, "ticket", {"request_id": req["id"], "flow": "manual", "note": "Help", "confirmed": True})
    restricted = {"id": "agent-mai", "role": "AGENT", "scopes": ["tickets:read", "tickets:write"], "departments": ["CARD_SUPPORT"]}
    assert store.tickets(restricted, limit=50)["total"] == 0
    with pytest.raises(SupportError) as missing:
        store.ticket(restricted, created["id"])
    assert missing.value.status == 404
    with pytest.raises(SupportError):
        store.change_ticket(restricted, created["id"], "claim", {"version": 1})


def test_invalid_runtime_configuration_preserves_manual_intake(app, tmp_path):
    config = yaml.safe_load((tmp_path / "config.yaml").read_text())
    config["model"]["backend"] = "modal_prototype"
    config["model"]["serving_manifest"] = str(tmp_path / "missing-manifest.json")
    path = tmp_path / "degraded.yaml"
    path.write_text(yaml.safe_dump(config))
    degraded = create_assistant_app(path, demo_login=True)
    assert readiness(degraded.state.container)["manual"] is True
    assert compatibility(degraded.state.container)["reason"] == "RUNTIME_CONFIGURATION_UNAVAILABLE"

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=degraded), base_url="http://test") as client:
            auth = await login(client)
            request = await intake(client, auth, "Please help manually")
            assert request.status_code == 200 and request.json()["routing"]["kind"] == "UNAVAILABLE"
    asyncio.run(run())
