from __future__ import annotations

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import yaml

from apps.support.main import create_support_app
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.support.store import SupportStore


@pytest.fixture
def app(tmp_path):
    config = yaml.safe_load((Path(__file__).parents[1] / "configs/support_mock.yaml").read_text())
    config["paths"] = {key: str(tmp_path / key) for key in config["paths"]}
    config["paths"]["database"] = str(tmp_path / "app.db")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return create_support_app(path, demo_login=True)


async def login(client, profile="customer-linh"):
    response = await client.post("/support/api/demo/login", json={"profile_id": profile})
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


async def intake(client, headers, text="My card is damaged.", key="request-1"):
    return await client.post("/support/api/requests", json={"text": text},
                             headers={**headers, "Idempotency-Key": key})


async def ticket(client, headers, request_id, **overrides):
    payload = {"request_id": request_id, "flow": "damaged_card", "card_id": "card-linh-1",
               "confirmed": True, **overrides}
    return await client.post("/support/api/tickets", json=payload,
                             headers={**headers, "Idempotency-Key": "ticket-1"})


@pytest.mark.parametrize("text,flow", [
    ("I lost my card.", "lost_card"), ("My card is damaged.", "damaged_card"),
    ("My card was declined.", "declined_card"),
])
def test_three_confirmed_workflows_and_customer_visibility(app, text, flow):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            first = await intake(client, auth, text)
            assert first.status_code == 200
            assert first.json()["routing"]["kind"] == "SUPPORTED"
            assert first.json()["routing"]["flow"] == flow
            assert not (await client.get("/support/api/tickets", headers=auth)).json()
            extra = {"transaction_id": "txn-linh-1"} if flow == "declined_card" else {}
            created = await ticket(client, auth, first.json()["id"], flow=flow, **extra)
            assert created.status_code == 200, created.text
            data = created.json()
            assert data["status"] == "OPEN" and data["assignee_id"] is None
            assert data["card"]["last4"] == "4821"
            assert "prediction" not in data
            again = await ticket(client, auth, first.json()["id"], flow=flow, **extra)
            assert again.json() == data
            assert len((await client.get("/support/api/tickets", headers=auth)).json()) == 1
            with sqlite3.connect(app.state.container.repository.database_path) as c:
                assert c.execute("SELECT COUNT(*) FROM support_ticket_audit").fetchone()[0] == 1
    asyncio.run(run())


def test_ownership_roles_confirmation_and_csrf_are_enforced(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/support/api/tickets")).status_code == 401
            auth = await login(client)
            assert (await intake(client, {}, "hello")).status_code == 403  # Cookie requires CSRF.
            assert (await client.post("/support/api/demo/login", json={"profile_id": "agent-mai"},
                                      headers={"Origin": "https://other.invalid"})).status_code == 403
            request = (await intake(client, auth)).json()
            assert (await ticket(client, auth, request["id"], confirmed=False)).status_code == 422
            assert (await ticket(client, auth, request["id"], card_id="card-minh-1")).status_code == 404
            created = (await ticket(client, auth, request["id"])).json()
            other = await login(client, "customer-minh")
            assert (await client.get(f"/support/api/tickets/{created['id']}", headers=other)).status_code == 404
            assert (await client.get(f"/support/api/requests/{request['id']}", headers=other)).status_code == 404
            assert (await client.get("/support/api/tickets", headers=other)).json() == []
            assert all(card["id"].startswith("card-minh") for card in
                       (await client.get("/support/api/cards", headers=other)).json())
            assert (await client.post(f"/support/api/tickets/{created['id']}/claim", json={"version": 1}, headers=auth)).status_code == 403
            agent = await login(client, "agent-mai")
            assert (await client.get("/support/api/cards", headers=agent)).status_code == 403
            assert (await intake(client, agent)).status_code == 403
    asyncio.run(run())


def test_request_keys_are_per_customer_and_retries_survive_restart(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            first = (await intake(client, auth)).json()
            assert (await intake(client, auth)).json() == first
            assert (await intake(client, auth, text="I lost my card.")).status_code == 409
            other = await login(client, "customer-minh")
            second = (await intake(client, other)).json()
            assert second["id"] != first["id"]
            app.state.container.prediction_service.gateway.predict = Mock(side_effect=AssertionError("must not re-infer"))
            assert (await intake(client, auth)).json() == first
            # Read the stored request through a new store to prove durability.
            reopened = SupportStore(app.state.container.repository)
            assert reopened.request("customer-linh", first["id"]) == first
    asyncio.run(run())


def test_unsupported_rejected_and_unavailable_use_manual_intake(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            unsupported = (await intake(client, auth, "Where is my order?", "unsupported")).json()
            rejected = (await intake(client, auth, "Connect a crypto wallet", "rejected")).json()
            assert unsupported["routing"]["kind"] == "UNSUPPORTED"
            assert rejected["routing"]["kind"] == "REJECTED"
            app.state.container.prediction_service.gateway.predict = Mock(side_effect=RemoteInferenceError("private outage"))
            unavailable = await intake(client, auth, "Please help with my card", "unavailable")
            assert unavailable.status_code == 200 and "private outage" not in unavailable.text
            assert unavailable.json()["routing"]["kind"] == "UNAVAILABLE"
            created = await ticket(client, auth, unavailable.json()["id"], flow="manual", card_id=None)
            assert created.status_code == 200
            assert created.json()["text"] == "Please help with my card"
    asyncio.run(run())


def test_agent_claim_status_correction_audit_and_review_are_independent(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            customer = await login(client)
            request = (await intake(client, customer)).json()
            created = (await ticket(client, customer, request["id"])).json()
            path = f"/support/api/tickets/{created['id']}"
            agent = await login(client, "agent-mai")
            other_agent = await login(client, "agent-nam")
            claimed = (await client.post(path + "/claim", json={"version": 1}, headers=agent)).json()
            assert claimed["assignee_id"] == "agent-mai" and claimed["version"] == 2
            assert (await client.post(path + "/claim", json={"version": 2}, headers=other_agent)).status_code == 409
            invalid = await client.post(path + "/status", json={"version": 2, "status": "CLOSED", "note": "done"}, headers=agent)
            assert invalid.status_code == 409
            update = await client.post(path + "/status", json={"version": 2, "status": "IN_PROGRESS", "note": "Đã tiếp nhận kiểm tra thẻ"}, headers=agent)
            assert update.status_code == 200
            assert (await client.post(path + "/status", json={"version": 2, "status": "RESOLVED", "note": "stale"}, headers=agent)).status_code == 409
            correction = await client.post(path + "/classification", json={
                "version": 3, "intent": "report_lost_card", "reason": "Khách hàng xác nhận thẻ đã bị mất",
            }, headers=agent)
            assert correction.status_code == 200, correction.text
            detail = correction.json()
            assert detail["flow"] == "lost_card" and detail["status"] == "IN_PROGRESS"
            assert detail["feedback"][0]["status"] == "PENDING_REVIEW"
            assert detail["prediction"]["prediction"]["predicted_intent"] == "damaged_card"
            resolved = await client.post(path + "/status", json={"version": 4, "status": "RESOLVED", "note": "Đã hoàn tất yêu cầu demo"}, headers=agent)
            assert resolved.status_code == 200
            public = (await client.get(path, headers=customer)).json()
            assert public["status"] == "RESOLVED" and public["assignee_name"] == "Mai Anh"
            assert "feedback" not in public and "prediction" not in public
            reviews = app.state.container.repository.list_reviews()
            assert len(reviews) == 1 and reviews[0]["status"] == "PENDING" and reviews[0]["human_label"] is None
            actions = [item["action"] for item in resolved.json()["history"]]
            assert actions == ["CREATED", "CLAIMED", "STATUS_UPDATED", "CLASSIFICATION_CORRECTED", "STATUS_UPDATED"]
    asyncio.run(run())


def test_create_ticket_and_audit_roll_back_together_and_concurrent_retry_is_unique(app):
    store = app.state.support_store
    actor = {"id": "customer-linh", "role": "CUSTOMER"}
    request = store.save_request(actor["id"], "request", "damaged card", {
        "version": "card-support-v1", "flow": "damaged_card", "kind": "SUPPORTED",
    })
    payload = {"request_id": request["id"], "flow": "damaged_card", "card_id": "card-linh-1",
               "transaction_id": None, "note": "", "confirmed": True}
    with sqlite3.connect(store.repository.database_path) as c:
        c.execute("CREATE TRIGGER fail_audit BEFORE INSERT ON support_ticket_audit BEGIN SELECT RAISE(ABORT, 'injected'); END")
    with pytest.raises(sqlite3.IntegrityError):
        store.create_ticket(actor, "ticket", payload)
    with sqlite3.connect(store.repository.database_path) as c:
        assert c.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM support_ticket_receipts").fetchone()[0] == 0
        c.execute("DROP TRIGGER fail_audit")
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: store.create_ticket(actor, "ticket", payload), range(4)))
    assert all(result == results[0] for result in results)
    with sqlite3.connect(store.repository.database_path) as c:
        assert c.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM support_ticket_audit").fetchone()[0] == 1
