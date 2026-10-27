from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import yaml

from apps.api.main import create_app
from intent_mlops.simulation.continuation import ReadOnlyRepository


@pytest.fixture
def app(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/base.yaml").read_text())
    config["paths"] = {name: str(tmp_path / name) for name in config["paths"]}
    config["paths"]["database"] = str(tmp_path / "app.db")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return create_app(str(path), enable_stream=False)


def seed(repository, count=4, *, only_oldest_pending=False):
    events, reviews = [], []
    start = datetime(2026, 10, 24, tzinfo=UTC)
    for i in range(count):
        timestamp = (start + timedelta(seconds=i)).isoformat()
        status = "REVIEWED" if only_oldest_pending and i else "PENDING"
        text = "crypto_100% wallet" if i == 0 else f"request {i}"
        events.append((f"e{i:04}", timestamp, text, "mock-v1", "schema-v1", "banking",
                       "wallet" if i == 0 else "balance", .9, '{"balance":0.9}', .8, 1,
                       "REVIEWED" if status == "REVIEWED" else "QUEUED"))
        reviews.append((f"r{i:04}", f"e{i:04}", "OOD", status, timestamp))
    with sqlite3.connect(repository.database_path) as connection:
        connection.executemany("""INSERT INTO prediction_events (
            id, timestamp, text, model_version, schema_version, predicted_domain,
            predicted_intent, confidence, probabilities_json, ood_score, is_ood, review_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", events)
        connection.executemany("""INSERT INTO review_queue
            (id, event_id, reason, status, created_at) VALUES (?, ?, ?, ?, ?)""", reviews)


def test_pending_queue_finds_old_record_beyond_latest_thousand(app):
    repository = app.state.container.repository
    seed(repository, count=1005, only_oldest_pending=True)
    assert all(row["event_id"] != "e0000" for row in repository.list_reviews(1000))
    page = repository.pending_review_page()
    assert page["total"] == page["pending_total"] == 1
    assert [row["event_id"] for row in page["items"]] == ["e0000"]
    assert page["items"][0]["model_version"] == "mock-v1"
    readonly = ReadOnlyRepository(repository.database_path)
    assert readonly.pending_review_page() == page


def test_queue_http_paging_search_and_completion(app):
    seed(app.state.container.repository)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            first = (await client.get("/reviews/queue", params={"limit": 2})).json()
            second = (await client.get("/reviews/queue", params={"limit": 2, "offset": 2})).json()
            assert first["total"] == first["pending_total"] == 4
            assert [row["event_id"] for row in first["items"]] == ["e0000", "e0001"]
            assert [row["event_id"] for row in second["items"]] == ["e0002", "e0003"]
            for search in ("wallet", "%", "_", "crypto_100%"):
                page = (await client.get("/reviews/queue", params={"search": search})).json()
                assert page["total"] == 1 and page["pending_total"] == 4
                assert page["items"][0]["event_id"] == "e0000"
            intent = (await client.get("/reviews/queue", params={"search": "balance"})).json()
            assert intent["total"] == 3
            empty = (await client.get("/reviews/queue", params={"search": "' OR 1=1 --"})).json()
            assert empty["items"] == [] and empty["total"] == 0 and empty["pending_total"] == 4
            response = await client.post(
                "/reviews/e0000/complete", json={"label": "wallet", "result": "EXISTING_INTENT"},
            )
            assert response.status_code == 200
            remaining = (await client.get("/reviews/queue", params={"limit": 2})).json()
            assert remaining["total"] == remaining["pending_total"] == 3
            assert [row["event_id"] for row in remaining["items"]] == ["e0001", "e0002"]
            # Keep the existing unpaginated endpoint contract for other consumers.
            assert isinstance((await client.get("/reviews")).json(), list)

    asyncio.run(run())


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}, {"search": "x" * 201}])
def test_queue_rejects_invalid_pagination(app, params):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/reviews/queue", params=params)).status_code == 422

    asyncio.run(run())


def test_queue_empty_pages_and_stable_order_when_times_match(app):
    repository = app.state.container.repository
    seed(repository)
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute("UPDATE review_queue SET created_at = 'same-time'")
    first = repository.pending_review_page(limit=2)
    second = repository.pending_review_page(limit=2, offset=2)
    assert [row["event_id"] for row in first["items"] + second["items"]] == [
        "e0000", "e0001", "e0002", "e0003",
    ]
    beyond = repository.pending_review_page(offset=100)
    assert beyond["items"] == [] and beyond["total"] == 4
