from __future__ import annotations

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest

from intent_mlops.assistant.activities import ActivityStore, calculate
from intent_mlops.assistant.catalog import CATALOG, DOMAINS, catalog
from intent_mlops.support.store import SupportError
from tests.test_support_portal import app as support_app_fixture
from tests.test_support_portal import intake, login, ticket

app = support_app_fixture


def tomorrow():
    return (datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")) + timedelta(days=1)).date().isoformat()


async def execute(client, auth, request, kind, parameters=None, confirmed=True, key="action"):
    return await client.post("/assistant/api/activities", headers={**auth, "Idempotency-Key": key}, json={
        "request_id": request, "kind": kind, "parameters": parameters or {}, "confirmed": confirmed,
    })


def test_catalog_uses_canonical_domains_for_all_117_champion_intents():
    manifest = catalog()
    assert manifest["model_reference_label_count"] == 117
    assert len(manifest["domains"]) == 10
    assert set(CATALOG["intent_to_domain"].values()) == set(DOMAINS)
    assert "balance" in CATALOG["intent_to_domain"]
    assert all(d["capabilities"] for d in manifest["domains"])
    assert sum(len(d["capabilities"]) for d in manifest["domains"]) == 30
    assert manifest["version"] == "personal-assistant-v2"


@pytest.mark.parametrize("message,kind,parameters,status", [
    ("Show my meetings", "meeting_schedule", {}, "DONE"),
    ("Remind me to bring documents", "reminder", {"title": "Tài liệu công tác", "due_at": "2099-10-24T08:00:00+07:00"}, "ACTIVE"),
    ("Add a task", "todo_list_update", {"title": "Chuẩn bị hồ sơ"}, "ACTIVE"),
    ("I want to request leave", "pto_request", {"start_date": tomorrow(), "end_date": tomorrow(), "reason": "Việc gia đình"}, "PENDING"),
    ("My leave status", "pto_request_status", {}, "DONE"),
    ("My leave balance", "pto_balance", {}, "DONE"),
    ("Show my to do list", "todo_list", {}, "DONE"),
    ("Show shopping list", "shopping_list", {}, "DONE"),
    ("Check flight", "flight_status", {"flight_number": "LM218"}, "DONE"),
    ("Suggest a restaurant", "restaurant_suggestion", {}, "DONE"),
    ("Make a restaurant reservation", "restaurant_reservation", {"restaurant_id": "restaurant-moc", "date": tomorrow(), "time": "19:00", "guests": 3}, "CONFIRMED"),
    ("My balance", "balance", {}, "DONE"),
    ("Show transactions", "transactions", {}, "DONE"),
    ("Show spending history", "spending_history", {}, "DONE"),
    ("Calculate total", "calculator", {"expression": "(200 + 50) * 2"}, "DONE"),
    ("Convert units", "measurement_conversion", {"value": 2, "from_unit": "km", "to_unit": "m"}, "DONE"),
    ("What time is it", "time", {}, "DONE"),
    ("What date is it", "date", {}, "DONE"),
    ("What can I ask you", "what_can_i_ask_you", {}, "DONE"),
])
def test_each_enabled_business_flow_routes_executes_and_replays(app, message, kind, parameters, status):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            request = (await intake(client, auth, message)).json()
            assert request["routing"]["flow"] == kind
            with app.state.support_store.connect() as c:
                event = json.loads(c.execute("SELECT prediction_json FROM support_requests WHERE id = ?", (request["id"],)).fetchone()[0])
            assert event["prediction"]["predicted_domain"] == "discovered"
            assert request["routing"]["domain"] != "discovered"
            assert (await client.get("/assistant/api/activities", headers=auth)).json() == []
            first = await execute(client, auth, request["id"], kind, parameters)
            assert first.status_code == 200, first.text
            result = first.json()
            assert result["status"] == status and "prediction" not in result
            assert (await execute(client, auth, request["id"], kind, parameters)).json() == result
            assert len((await client.get("/assistant/api/activities", headers=auth)).json()) == 1
            reopened = ActivityStore(app.state.support_store)
            assert reopened.view({"id": "customer-linh", "role": "CUSTOMER"}, result["id"]) == result
    asyncio.run(run())


def test_activity_ownership_confirmation_parameter_checks_and_same_key_isolation(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            request = (await intake(client, auth, "Remind me tomorrow")).json()
            params = {"title": "Nhắc tôi", "due_at": "2099-01-01T08:00:00+07:00"}
            assert (await execute(client, auth, request["id"], "reminder", params, confirmed=False)).status_code == 422
            for bad in ({"title": "A", "due_at": "bad"}, {"title": "A", "due_at": "2000-01-01T08:00:00+07:00"}, {"title": "A", "due_at": "2099-01-01T08:00:00"}, {**params, "owner_id": "customer-minh"}):
                assert (await execute(client, auth, request["id"], "reminder", bad)).status_code == 422
            created = (await execute(client, auth, request["id"], "reminder", params)).json()
            assert (await execute(client, auth, request["id"], "reminder", {**params, "title": "Other"})).status_code == 409
            assert (await execute(client, auth, request["id"], "todo_list", key="another")).status_code == 409
            other = await login(client, "customer-minh")
            assert (await client.get(f"/assistant/api/activities/{created['id']}", headers=other)).status_code == 404
            assert (await execute(client, other, request["id"], "reminder", params)).status_code == 404
            other_request = (await intake(client, other, "Remind me tomorrow")).json()
            second = (await execute(client, other, other_request["id"], "reminder", params)).json()
            assert second["id"] != created["id"]
            assert len((await client.get("/assistant/api/activities", headers=other)).json()) == 1
            agent = await login(client, "agent-mai")
            assert len((await client.get("/assistant/api/activities", headers=agent)).json()) == 2
            assert (await execute(client, agent, request["id"], "todo_list")).status_code == 403
    asyncio.run(run())


def test_cancel_reservation_checks_owner_confirmation_and_preserves_receipt(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            request = (await intake(client, auth, "Restaurant reservation")).json()
            params = {"restaurant_id": "restaurant-moc", "date": tomorrow(), "time": "19:30", "guests": 2}
            original = (await execute(client, auth, request["id"], "restaurant_reservation", params)).json()
            path = f"/assistant/api/activities/{original['id']}/cancel"
            other = await login(client, "customer-minh")
            assert (await client.post(path, json={"version": 1, "confirmed": True}, headers=other)).status_code == 404
            assert (await client.post(path, json={"version": 1, "confirmed": False}, headers=auth)).status_code == 422
            assert (await client.post(path, json={"version": 2, "confirmed": True}, headers=auth)).status_code == 409
            cancelled = (await client.post(path, json={"version": 1, "confirmed": True}, headers=auth)).json()
            assert cancelled["status"] == "CANCELLED" and len(cancelled["history"]) == 2
            assert (await client.post(path, json={"version": 1, "confirmed": True}, headers=auth)).json() == cancelled
            assert (await execute(client, auth, request["id"], "restaurant_reservation", params)).json() == original
            # Cancellation through the intent workflow updates the original record atomically too.
            request2 = (await intake(client, auth, "Restaurant reservation", "booking2")).json()
            booking2 = (await execute(client, auth, request2["id"], "restaurant_reservation", params, key="book2")).json()
            cancel_request = (await intake(client, auth, "Cancel my reservation", "cancel2")).json()
            done = await execute(client, auth, cancel_request["id"], "cancel_reservation", {"reservation_id": booking2["id"]}, key="cancel2")
            assert done.status_code == 200
            assert (await client.get(f"/assistant/api/activities/{booking2['id']}", headers=auth)).json()["status"] == "CANCELLED"
    asyncio.run(run())


def test_domain_read_data_is_scoped_and_feedback_never_reexecutes_or_overwrites_model(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            req = (await intake(client, auth, "Show my transactions")).json()
            created = (await execute(client, auth, req["id"], "transactions")).json()
            assert all(t["id"].startswith("txn-linh") for t in created["result"]["items"])
            path = f"/assistant/api/activities/{created['id']}"
            assert (await client.post(path + "/feedback", json={"intent": "spending_history", "reason": "Chi tiêu"}, headers=auth)).status_code == 403
            agent = await login(client, "agent-mai")
            corrected = (await client.post(path + "/feedback", json={"intent": "spending_history", "reason": "Khách hàng hỏi lịch sử chi tiêu"}, headers=agent)).json()
            assert corrected["kind"] == "transactions" and corrected["result"] == created["result"]
            assert corrected["prediction"]["prediction"]["predicted_intent"] == "transactions"
            assert corrected["feedback"][0]["status"] == "PENDING_REVIEW"
            reviews = app.state.container.repository.list_reviews()
            assert len(reviews) == 1 and reviews[0]["human_label"] is None and reviews[0]["status"] == "PENDING"
            assert "feedback" not in (await client.get(path, headers=auth)).json()
    asyncio.run(run())


def test_one_request_cannot_create_both_ticket_and_activity(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            req = (await intake(client, auth)).json()
            assert (await ticket(client, auth, req["id"])).status_code == 200
            assert (await execute(client, auth, req["id"], "todo_list")).status_code == 409
            req2 = (await intake(client, auth, "Show my meetings", "req2")).json()
            assert (await execute(client, auth, req2["id"], "meeting_schedule")).status_code == 200
            assert (await ticket(client, auth, req2["id"], flow="manual", card_id=None,
                                 )).status_code == 409
    asyncio.run(run())


@pytest.mark.parametrize("expression", ["__import__('os').getcwd()", "2 ** 100000", "1 / 0", "1e300 * 1e300", "True + 1", "[1,2]", "1+" ])
def test_calculator_rejects_code_invalid_and_unbounded_math(expression):
    with pytest.raises(SupportError):
        calculate(expression)


def test_activity_atomicity_concurrent_retry_and_user_override_review(app):
    store, support = app.state.activity_store, app.state.support_store
    actor = {"id": "customer-linh", "role": "CUSTOMER"}
    request = support.save_request(actor["id"], "request", "test", {"flow": "manual"})
    payload = {"request_id": request["id"], "kind": "todo_list_update", "parameters": {"title": "Bring documents"}, "confirmed": True}
    with sqlite3.connect(support.repository.database_path) as c:
        c.execute("CREATE TRIGGER fail_activity_audit BEFORE INSERT ON assistant_activity_audit BEGIN SELECT RAISE(ABORT, 'injected'); END")
    with pytest.raises(sqlite3.IntegrityError):
        store.execute(actor, "key", payload)
    with sqlite3.connect(support.repository.database_path) as c:
        assert c.execute("SELECT COUNT(*) FROM assistant_activities").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM assistant_activity_receipts").fetchone()[0] == 0
        c.execute("DROP TRIGGER fail_activity_audit")
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: store.execute(actor, "key", payload), range(4)))
    assert all(result == results[0] for result in results)
    with sqlite3.connect(support.repository.database_path) as c:
        assert c.execute("SELECT COUNT(*) FROM assistant_activities").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM assistant_activity_feedback").fetchone()[0] == 1
