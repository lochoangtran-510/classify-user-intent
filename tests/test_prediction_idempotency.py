from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import yaml

from apps.api.main import create_app
from intent_mlops.db import repository as repository_module
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.idempotency import IdempotencyConflict, PredictionInProgress
from intent_mlops.inference.gateway import MockModelGateway, RemoteInferenceError
from intent_mlops.inference.service import PredictionService
from intent_mlops.monitoring.ood import KeywordOODDetector

TEXT = "Connect a crypto wallet"


def service_for(repository):
    return PredictionService(MockModelGateway(), KeywordOODDetector(), repository, 0.70)


@pytest.fixture
def service(tmp_path):
    repository = SQLiteRepository(tmp_path / "app.db")
    repository.initialize()
    return service_for(repository)


@pytest.fixture
def api(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/base.yaml").read_text())
    config["paths"] = {
        "runtime_dir": str(tmp_path), "database": str(tmp_path / "app.db"),
        "artifact_dir": str(tmp_path / "artifacts"),
        "local_registry": str(tmp_path / "registry.json"),
        "deployment_pointer": str(tmp_path / "deployment.json"),
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return create_app(str(path)), path


def test_retry_keeps_original_result_after_review_and_restart(service):
    gateway = Mock(wraps=service.gateway)
    service.gateway = gateway
    event = service.predict(TEXT, idempotency_key="retry")
    service.repository.complete_review(event.event_id, "crypto_wallet", "2026-10-23")
    recovered = service_for(SQLiteRepository(service.repository.database_path))
    recovered.gateway.predict = Mock(side_effect=AssertionError("Replay must not invoke inference"))
    assert recovered.predict(TEXT, idempotency_key="retry") == event
    assert gateway.predict.call_count == 1
    assert recovered.repository.counts()["prediction_events"] == 1
    reviews = recovered.repository.list_reviews()
    assert len(reviews) == 1 and reviews[0]["status"] == "REVIEWED"


def test_different_payload_conflicts_and_new_key_creates_new_event(service):
    first = service.predict(TEXT, idempotency_key="one")
    with pytest.raises(IdempotencyConflict):
        service.predict(TEXT + " ", idempotency_key="one")
    second = service.predict(TEXT, idempotency_key="two")
    assert first.event_id != second.event_id
    assert service.repository.counts()["prediction_events"] == 2
    assert service.repository.counts()["review_queue"] == 2


def test_no_key_preserves_independent_requests(service):
    assert service.predict(TEXT).event_id != service.predict(TEXT).event_id
    assert service.repository.counts()["review_queue"] == 2


@pytest.mark.parametrize("key", ["", " ", "a b", "x" * 129, "\t", "é"])
def test_service_rejects_invalid_keys_before_inference(service, key):
    service.gateway = Mock()
    with pytest.raises(ValueError, match="Idempotency-Key"):
        service.predict(TEXT, idempotency_key=key)
    service.gateway.predict.assert_not_called()
    assert service.repository.counts()["prediction_events"] == 0


def test_inference_failure_releases_claim_for_retry(service):
    original = service.gateway.predict
    service.gateway.predict = Mock(side_effect=RemoteInferenceError("unavailable"))
    with pytest.raises(RemoteInferenceError):
        service.predict(TEXT, idempotency_key="failed")
    service.gateway.predict = original
    event = service.predict(TEXT, idempotency_key="failed")
    assert service.predict(TEXT, idempotency_key="failed") == event
    assert service.repository.counts()["prediction_events"] == 1


@pytest.mark.parametrize("table,operation", [
    ("review_queue", "INSERT"), ("prediction_events", "UPDATE"),
    ("prediction_requests", "UPDATE"),
])
def test_receipt_event_and_review_roll_back_together(service, table, operation):
    with sqlite3.connect(service.repository.database_path) as connection:
        connection.execute(f"""CREATE TRIGGER fail_commit BEFORE {operation} ON {table}
            BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        service.predict(TEXT, idempotency_key="atomic")
    assert service.repository.counts()["prediction_events"] == 0
    assert service.repository.counts()["review_queue"] == 0
    with sqlite3.connect(service.repository.database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM prediction_requests").fetchone()[0] == 0
        connection.execute("DROP TRIGGER fail_commit")
    event = service.predict(TEXT, idempotency_key="atomic")
    assert service.predict(TEXT, idempotency_key="atomic") == event
    assert service.repository.counts()["review_queue"] == 1


def test_lost_acknowledgement_after_commit_does_not_release_completed_receipt(service, monkeypatch):
    save = service.repository.save_prediction

    def commit_then_fail(*args, **kwargs):
        save(*args, **kwargs)
        raise TimeoutError("response lost after commit")

    monkeypatch.setattr(service.repository, "save_prediction", commit_then_fail)
    with pytest.raises(TimeoutError):
        service.predict(TEXT, idempotency_key="lost")
    monkeypatch.setattr(service.gateway, "predict", Mock(side_effect=AssertionError("must replay")))
    replay = service.predict(TEXT, idempotency_key="lost")
    assert replay.event_id == service.repository.list_prediction_events()[0].event_id
    assert service.repository.counts()["review_queue"] == 1


def test_restart_can_recover_expired_attempt_and_old_owner_cannot_commit(service, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(repository_module, "time", lambda: clock[0])
    fingerprint = hashlib.sha256(TEXT.encode()).hexdigest()
    owner, _ = service.repository.claim_prediction_request("abandoned", fingerprint)
    recovered = service_for(SQLiteRepository(service.repository.database_path))
    with pytest.raises(PredictionInProgress):
        recovered.predict(TEXT, idempotency_key="abandoned")
    clock[0] += 601
    with pytest.raises(IdempotencyConflict):
        recovered.predict("different", idempotency_key="abandoned")
    event = recovered.predict(TEXT, idempotency_key="abandoned")
    with pytest.raises(PredictionInProgress):
        service.repository.save_prediction(
            replace(event, event_id="stale"), review_reason="OOD",
            request_key="abandoned", request_owner=owner,
        )
    service.repository.release_prediction_request("abandoned", owner)
    assert recovered.predict(TEXT, idempotency_key="abandoned") == event
    assert recovered.repository.counts()["prediction_events"] == 1
    assert recovered.repository.counts()["review_queue"] == 1


def test_old_database_is_upgraded_without_losing_events(service):
    event = service.predict(TEXT)
    with sqlite3.connect(service.repository.database_path) as connection:
        connection.execute("DROP TABLE prediction_requests")
    recovered = SQLiteRepository(service.repository.database_path)
    recovered.initialize()
    assert recovered.list_prediction_events()[0].event_id == event.event_id
    new_service = service_for(recovered)
    first = new_service.predict(TEXT, idempotency_key="new")
    assert new_service.predict(TEXT, idempotency_key="new") == first
    assert recovered.counts()["prediction_events"] == 2


def test_http_lost_response_replays_after_api_restart_and_model_change(api):
    app, path = api
    service = app.state.container.prediction_service
    service.gateway.predict = Mock(wraps=service.gateway.predict)

    class LostResponse(httpx.ASGITransport):
        expected = None

        async def handle_async_request(self, request):
            response = await super().handle_async_request(request)
            await response.aread()
            self.expected = response.json()
            raise httpx.ReadTimeout("response lost after commit", request=request)

    async def run():
        headers = {"Idempotency-Key": "http-retry"}
        transport = LostResponse(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with pytest.raises(httpx.ReadTimeout):
                await client.post("/predict", json={"text": TEXT}, headers=headers)
        config = yaml.safe_load(path.read_text())
        config["model"]["version"] = "different-model"
        path.write_text(yaml.safe_dump(config))
        restarted = create_app(str(path))
        restarted.state.container.prediction_service.gateway.predict = Mock(
            side_effect=AssertionError("Replay must not run the new model"),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=restarted), base_url="http://test",
        ) as client:
            response = await client.post("/predict", json={"text": TEXT}, headers=headers)
            assert response.status_code == 200
            assert response.json() == transport.expected
            conflict = await client.post("/predict", json={"text": "different"}, headers=headers)
            assert conflict.status_code == 409
            for key in ("", " ", "a b", "x" * 129):
                invalid = await client.post(
                    "/predict", json={"text": TEXT}, headers={"Idempotency-Key": key},
                )
                assert invalid.status_code == 422
        assert service.gateway.predict.call_count == 1
        assert service.repository.counts()["prediction_events"] == 1
        assert service.repository.counts()["review_queue"] == 1

    asyncio.run(run())


def test_concurrent_api_instances_share_claim_without_holding_database_lock(api):
    app, path = api
    other = create_app(str(path))
    entered, release = threading.Event(), threading.Event()
    gateway = app.state.container.prediction_service.gateway
    original = gateway.predict
    calls = []

    def slow_predict(text):
        calls.append(text)
        entered.set()
        if not release.wait(10):
            raise TimeoutError("test inference did not release")
        return original(text)

    gateway.predict = slow_predict

    async def run():
        async with (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://first") as first,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=other), base_url="http://second") as second,
        ):
            headers = {"Idempotency-Key": "concurrent"}
            pending = asyncio.create_task(first.post("/predict", json={"text": TEXT}, headers=headers))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                busy = await second.post("/predict", json={"text": TEXT}, headers=headers)
                assert busy.status_code == 409 and busy.headers["Retry-After"] == "1"
                conflict = await second.post("/predict", json={"text": "different"}, headers=headers)
                assert conflict.status_code == 409
                # Another key can write while the first worker is inside inference.
                unrelated = await second.post(
                    "/predict", json={"text": "Please cancel my transfer"},
                    headers={"Idempotency-Key": "unrelated"},
                )
                assert unrelated.status_code == 200
            finally:
                release.set()
                response = await pending
            assert response.status_code == 200
            replay = await second.post("/predict", json={"text": TEXT}, headers=headers)
            assert replay.status_code == 200 and replay.json() == response.json()
        assert calls == [TEXT]
        assert app.state.container.repository.counts()["prediction_events"] == 2
        assert app.state.container.repository.counts()["review_queue"] == 1

    asyncio.run(run())
