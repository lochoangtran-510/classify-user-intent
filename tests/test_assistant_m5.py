"""M5: demo distances and owned, immutable result replay without reexecution."""
import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import pytest

from intent_mlops.inference.gateway import RemoteInferenceError
from tests.test_assistant import execute
from tests.test_support_portal import app as app_fixture
from tests.test_support_portal import intake, login, ticket

app = app_fixture


def test_distance_routes_both_languages_and_reads_versioned_demo_data(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            resources = (await client.get("/assistant/api/resources", headers=auth)).json()
            assert {p["id"] for p in resources["distance_locations"]} == {"office-may", "central-station", "demo-airport", "demo-hotel"}
            for i, message in enumerate(("How far is the station?", "Khoảng cách giữa hai địa điểm bao xa?")):
                req = (await intake(client, auth, message, f"distance-{i}")).json()
                assert req["routing"]["flow"] == "distance" and req["routing"]["domain"] == "auto_and_commute"
                params = {"origin_id": "office-may", "destination_id": "central-station"}
                if i:
                    params = {"origin_id": "central-station", "destination_id": "office-may"}
                response = await execute(client, auth, req["id"], "distance", params, confirmed=False, key=f"distance-{i}")
                assert response.status_code == 200, response.text
                result = response.json()
                assert result["result"]["distance_km"] == 8.5
                assert result["result"]["data_version"] == "distance-demo-v1"
                assert not result["cancellable"] and result["status"] == "DONE"
                assert (await execute(client, auth, req["id"], "distance", params, confirmed=False, key=f"distance-{i}")).json() == result
            req = (await intake(client, auth, "distance", "same-place")).json()
            result = await execute(client, auth, req["id"], "distance", {"origin_id": "demo-hotel", "destination_id": "demo-hotel"}, key="same-place")
            assert result.json()["result"]["distance_km"] == 0
    asyncio.run(run())


@pytest.mark.parametrize("kind,parameters", [
    ("distance", {}),
    ("distance", {"origin_id": "unknown", "destination_id": "central-station"}),
    ("distance", {"origin_id": [], "destination_id": "central-station"}),
    ("distance", {"origin_id": "office-may", "destination_id": "central-station", "owner_id": "customer-minh"}),
    ("repeat", {"activity_id": ""}),
    ("repeat", {"activity_id": 123}),
    ("repeat", {"owner_id": "customer-minh"}),
])
def test_m5_invalid_input_does_not_commit_an_activity_or_receipt(app, kind, parameters):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            req = (await intake(client, auth, kind)).json()
            response = await execute(client, auth, req["id"], kind, parameters)
            assert response.status_code == 422, response.text
            with app.state.support_store.connect() as c:
                assert c.execute("SELECT COUNT(*) FROM assistant_activities").fetchone()[0] == 0
                assert c.execute("SELECT COUNT(*) FROM assistant_activity_receipts").fetchone()[0] == 0
    asyncio.run(run())


def test_missing_distance_can_be_corrected_or_sent_to_staff(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            req = (await intake(client, auth, "distance")).json()
            missing = await execute(client, auth, req["id"], "distance", {"origin_id": "demo-hotel", "destination_id": "demo-airport"})
            assert missing.status_code == 404 and missing.json()["code"] == "DISTANCE_NOT_AVAILABLE"
            fixed = await execute(client, auth, req["id"], "distance", {"origin_id": "central-station", "destination_id": "demo-airport"})
            assert fixed.status_code == 200 and fixed.json()["result"]["distance_km"] == 24
            req2 = (await intake(client, auth, "distance", "missing")).json()
            missing = await execute(client, auth, req2["id"], "distance", {"origin_id": "demo-hotel", "destination_id": "demo-airport"}, key="missing")
            assert missing.status_code == 404
            assert (await ticket(client, auth, req2["id"], flow="manual", card_id=None)).status_code == 200
    asyncio.run(run())


def test_repeat_snapshot_retry_cancellation_latest_and_permissions(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            req = (await intake(client, auth, "Remind me")).json()
            original = (await execute(client, auth, req["id"], "reminder", {"title": "Call dentist", "due_at": "2099-01-01T08:00:00+07:00"})).json()
            repeat_req = (await intake(client, auth, "Nhắc lại kết quả", "repeat")).json()
            assert repeat_req["routing"]["flow"] == "repeat"
            repeated = (await execute(client, auth, repeat_req["id"], "repeat", confirmed=False, key="repeat")).json()
            assert repeated["result"]["source_activity_id"] == original["id"]
            assert repeated["result"]["source_result"] == original["result"]
            assert repeated["result"]["source_status"] == "ACTIVE" and not repeated["cancellable"]
            path = "/assistant/api/activities/" + original["id"]
            assert (await client.get(path, headers=auth)).json() == original
            await client.post(path + "/cancel", headers=auth, json={"version": 1, "confirmed": True})
            assert (await execute(client, auth, repeat_req["id"], "repeat", confirmed=False, key="repeat")).json() == repeated
            newest = (await intake(client, auth, "Read again", "new-repeat")).json()
            current = (await execute(client, auth, newest["id"], "repeat", key="new-repeat")).json()
            assert current["result"]["source_activity_id"] == original["id"]  # Never selects another repeat.
            assert current["result"]["source_status"] == "CANCELLED"
            explicit = (await intake(client, auth, "Repeat", "explicit")).json()
            bad = await execute(client, auth, explicit["id"], "repeat", {"activity_id": repeated["id"]}, key="explicit")
            assert bad.status_code == 422 and bad.json()["code"] == "REPEAT_SOURCE_INVALID"
            assert (await execute(client, auth, explicit["id"], "repeat", {"activity_id": original["id"]}, key="explicit")).status_code == 200
            other = await login(client, "customer-minh")
            other_req = (await intake(client, other, "Repeat", "other")).json()
            for source in (original["id"], "HD-NOT-FOUND"):
                hidden = await execute(client, other, other_req["id"], "repeat", {"activity_id": source}, key="other")
                assert hidden.status_code == 404 and hidden.json()["code"] == "REPEAT_SOURCE_NOT_FOUND"
                assert "Call dentist" not in hidden.text
            empty = await execute(client, other, other_req["id"], "repeat", key="other")
            assert empty.status_code == 404 and empty.json()["code"] == "REPEAT_HISTORY_EMPTY"
            assert (await ticket(client, other, other_req["id"], flow="manual", card_id=None)).status_code == 200
            for profile in ("agent-mai", "operator-demo"):
                staff = await login(client, profile)
                assert (await execute(client, staff, repeat_req["id"], "repeat", key="staff")).status_code == 403
            with app.state.support_store.connect() as c:
                assert c.execute("SELECT COUNT(*) FROM assistant_activities WHERE kind='reminder'").fetchone()[0] == 1
                assert c.execute("SELECT COUNT(*) FROM assistant_activity_audit WHERE activity_id=?", (original["id"],)).fetchone()[0] == 2
    asyncio.run(run())


def test_repeat_and_distance_work_after_inference_failure(app):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            auth = await login(client)
            gateway = app.state.container.prediction_service.gateway
            gateway.predict = Mock(side_effect=RemoteInferenceError("offline"))
            req = (await intake(client, auth, "distance", "d")).json()
            assert req["routing"]["kind"] == "UNAVAILABLE"
            distance = await execute(client, auth, req["id"], "distance", {"origin_id": "office-may", "destination_id": "central-station"}, key="d")
            assert distance.status_code == 200
            req = (await intake(client, auth, "repeat", "r")).json()
            repeated = await execute(client, auth, req["id"], "repeat", key="r")
            assert repeated.status_code == 200 and repeated.json()["result"]["source_result"] == distance.json()["result"]
            assert gateway.predict.call_count == 2  # Intake only; repeat never calls the original handler/model.
    asyncio.run(run())


def test_concurrent_repeat_uses_one_receipt_and_does_not_reexecute_source(app):
    store, support = app.state.activity_store, app.state.support_store
    actor = {"id": "customer-linh", "role": "CUSTOMER"}
    req = support.save_request(actor["id"], "first", "first", {"flow": "todo_list_update"})
    original = store.execute(actor, "first", {"request_id": req["id"], "kind": "todo_list_update", "parameters": {"title": "One item"}, "confirmed": True})
    req = support.save_request(actor["id"], "again", "again", {"flow": "repeat"})
    payload = {"request_id": req["id"], "kind": "repeat", "parameters": {}, "confirmed": False}
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: store.execute(actor, "again", payload), range(8)))
    assert all(r == results[0] for r in results)
    assert results[0]["result"]["source_activity_id"] == original["id"]
    with support.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM assistant_activities").fetchone()[0] == 2
        assert c.execute("SELECT COUNT(*) FROM assistant_activity_receipts").fetchone()[0] == 2
        assert c.execute("SELECT COUNT(*) FROM assistant_activity_audit WHERE activity_id=?", (original["id"],)).fetchone()[0] == 1
        assert json.loads(c.execute("SELECT result_json FROM assistant_activities WHERE id=?", (original["id"],)).fetchone()[0]) == original["result"]
    # Transaction failure does not leave a read record or receipt behind.
    req = support.save_request(actor["id"], "failure", "failure", {"flow": "repeat"})
    with support.connect(write=True) as c:
        c.execute("CREATE TRIGGER fail_repeat BEFORE INSERT ON assistant_activity_audit BEGIN SELECT RAISE(ABORT, 'injected'); END")
    with pytest.raises(sqlite3.IntegrityError):
        store.execute(actor, "failure", {**payload, "request_id": req["id"]})
    with support.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM assistant_activities").fetchone()[0] == 2
