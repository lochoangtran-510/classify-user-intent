"""Verify the pinned website/Modal contract without network or GPU access."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import yaml

from apps.assistant.main import create_assistant_app
from intent_mlops.assistant.catalog import CATALOG
from intent_mlops.assistant.operations import sha256
from intent_mlops.config import PROJECT_ROOT
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway
from pipelines.check_assistant_modal import check, isolated_config


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMA_MODEL_MANIFEST_SHA256", sha256(PROJECT_ROOT / "configs/assistant_modal_manifest.json"))
    return isolated_config(tmp_path)


def result(gateway, text):
    unknown = "quantum" in text
    return {"known_label": "report_lost_card" if "lost" in text else "balance",
            "explicit_oos_score": .8 if unknown else .01, "ood_score": .5 if unknown else .03,
            "model_version": gateway.manifest["model_version"],
            "schema_version": gateway.manifest["schema_version"],
            "manifest_sha256": gateway.manifest_sha256, "threshold": gateway.manifest["threshold"],
            "server_latency_ms": 900., "cold_start": False, "prediction_source": "live_modal_gpu"}


def test_release_routes_real_gateway_outputs_and_keeps_receipts_after_restart(config, monkeypatch):
    calls = []
    def invoke(gateway, text):
        calls.append(text)
        return result(gateway, text)
    monkeypatch.setattr(ModalPrototypeGateway, "_invoke", invoke)
    report = asyncio.run(check(config))
    assert report["status"] == "passed" and len(calls) == 3
    assert report["model_version"] == CATALOG["reference_model_version"]
    assert report["modal_app"] == "intent-auto-66e5db1930067cbe"


@pytest.mark.parametrize("failure", ["outage", "checksum", "catalog"])
def test_unavailable_modal_accepts_manual_intake_without_mock_predictions(config, monkeypatch, failure):
    def invoke(gateway, text):
        if failure == "outage":
            raise RuntimeError("private credential or upstream error")
        return {**result(gateway, text), "manifest_sha256": "wrong"}
    remote = Mock(side_effect=invoke)
    monkeypatch.setattr(ModalPrototypeGateway, "_invoke", lambda self, text: remote(self, text))
    if failure == "catalog":
        monkeypatch.setenv("LUMA_MODEL_MANIFEST_SHA256", "wrong")
    app = create_assistant_app(config, demo_login=True)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            login = await client.post("/assistant/api/demo/login", json={"profile_id": "customer-linh"})
            headers = {"Authorization": "Bearer " + login.json()["access_token"], "Idempotency-Key": "outage"}
            response = await client.post("/assistant/api/requests", headers=headers, json={"text": "My balance"})
            assert response.status_code == 200
            assert response.json()["routing"]["kind"] == "UNAVAILABLE"
            assert "private" not in response.text
            assert (await client.post("/assistant/api/requests", headers=headers, json={"text": "My balance"})).json() == response.json()
            assert (await client.get("/ready")).json()["inference"]["status"] == "degraded"
    asyncio.run(run())
    assert remote.call_count == (0 if failure == "catalog" else 1)
    assert app.state.container.repository.list_prediction_events() == []


def test_modal_deadline_cancels_local_wait_without_retry(config):
    app = create_assistant_app(config, demo_login=True)
    gateway = app.state.container.prediction_service.gateway
    assert gateway.timeout_seconds == 300
    gateway.timeout_seconds = .01
    calls, cancelled = [], []
    async def slow(text):
        calls.append(text)
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.append(True)
    gateway._remote = SimpleNamespace(predict=SimpleNamespace(remote=SimpleNamespace(aio=slow)))
    with pytest.raises(RemoteInferenceError):
        gateway.predict("hello")
    assert calls == ["hello"] and cancelled == [True]


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_modal_deadlines_fail_closed(timeout):
    with pytest.raises(ValueError, match="timeout"):
        ModalPrototypeGateway(PROJECT_ROOT / "configs/assistant_modal_manifest.json", timeout_seconds=timeout)


def test_modal_overlay_pins_manifest_and_only_exposes_credential_to_assistant():
    overlay = yaml.safe_load((PROJECT_ROOT / "compose.vm-modal.yaml").read_text())
    assert set(overlay["services"]) == {"assistant"}
    service = overlay["services"]["assistant"]
    assert service["environment"]["LUMA_MODEL_MANIFEST_SHA256"] == sha256(PROJECT_ROOT / "configs/assistant_modal_manifest.json")
    assert service["secrets"] == ["modal-config"]
    assert service["volumes"][0]["read_only"] is True
