from __future__ import annotations

import asyncio
import json
import sqlite3

import httpx
import pytest

from intent_mlops.deployment.demo_http import create_demo_proxy
from intent_mlops.deployment.demo_store import DemoStore


def test_checkpoint_preserves_wal_review_and_nested_state_after_restart(tmp_path):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "checkpoint.json").write_text('{"sequence":3046}')
    persistent = tmp_path / "persistent"
    work = tmp_path / "work"
    commits = []
    store = DemoStore(persistent, lambda: commits.append(True), lambda: None)
    assert store.restore(work, seed) is None
    connection = sqlite3.connect(work / "app.db")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("CREATE TABLE reviews (id TEXT PRIMARY KEY, label TEXT)")
    connection.execute("INSERT INTO reviews VALUES ('event-1', 'gas_type')")
    connection.commit()
    generation = store.save(work, None)
    connection.close()
    restored = tmp_path / "after-restart"
    assert store.restore(restored, seed) == generation
    with sqlite3.connect(restored / "app.db") as db:
        assert db.execute("SELECT * FROM reviews").fetchall() == [("event-1", "gas_type")]
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert json.loads((restored / "checkpoint.json").read_text())["sequence"] == 3046
    assert len(commits) == 2


def test_incomplete_checkpoint_does_not_replace_current(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "checkpoint.json").write_text('{"sequence":1}')
    store = DemoStore(tmp_path / "volume", lambda: None, lambda: None)
    first = store.save(source, None)
    (source / "checkpoint.json").write_text('{"sequence":2}')

    def failed_commit():
        raise OSError("simulated storage failure")

    store.commit_volume = failed_commit
    with pytest.raises(OSError):
        store.save(source, first)
    assert json.loads((store.root / "current.json").read_text())["generation"] == first
    restored = tmp_path / "restored"
    store.restore(restored, source)
    assert json.loads((restored / "checkpoint.json").read_text())["sequence"] == 1


def test_corrupted_checkpoint_fails_closed(tmp_path):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "checkpoint.json").write_text("{}")
    store = DemoStore(tmp_path / "volume", lambda: None, lambda: None)
    generation = store.save(seed, None)
    (store.root / "checkpoints" / generation / "checkpoint.json").write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        store.restore(tmp_path / "restored", seed)


def test_auth_blocks_every_route_and_disallows_stream_and_training():
    calls = []

    async def invoke(*args):
        calls.append(args)
        return {"status": 200, "body": b'{"status":"ok"}', "content_type": "application/json"}

    async def run():
        app = create_demo_proxy(invoke, "x" * 32)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            for path in ["/health", "/docs", "/events", "/dashboard/state", "/reviews/queue"]:
                assert (await c.get(path)).status_code == 401
            assert not calls
            headers = {"Authorization": "Bearer " + "x" * 32}
            for path in ["/stream/start", "/dashboard/demo/retrain", "/stream/close"]:
                assert (await c.post(path, headers=headers)).status_code == 403
            assert not calls
            assert (await c.get("/health", headers=headers)).status_code == 200
            assert len(calls) == 1
            assert (await c.post("/predict", headers=headers, content=b"x" * 32769)).status_code == 413
            assert len(calls) == 1
            assert (await c.get("/reviews/queue?limit=25&search=wallet", headers=headers)).status_code == 200
            assert calls[-1][:3] == ("GET", "/reviews/queue", "limit=25&search=wallet")
            assert (await c.post("/reviews/queue", headers=headers)).status_code == 403
            assert len(calls) == 2

    asyncio.run(run())


def test_missing_secret_fails_closed():
    with pytest.raises(ValueError):
        create_demo_proxy(None, "")
