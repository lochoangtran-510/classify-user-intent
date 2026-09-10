from dataclasses import replace
from pathlib import Path

import pytest

from intent_mlops.bootstrap import build_container
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import PredictionEvent
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway, PrototypeOutputDetector
from intent_mlops.inference.qwen_runtime import verify_bundle

ROOT = Path(__file__).resolve().parents[1]


def response(gateway):
    return {"known_label": "balance", "explicit_oos_score": .03, "ood_score": .25,
            "model_version": gateway.manifest["model_version"],
            "schema_version": gateway.manifest["schema_version"],
            "manifest_sha256": gateway.manifest_sha256, "threshold": gateway.manifest["threshold"],
            "server_latency_ms": 120., "cold_start": True, "prediction_source": "live_modal_gpu"}


def gateway_fixture():
    gateway = ModalPrototypeGateway(ROOT / "configs/modal_v0_manifest.json")
    # Use an actual known label without depending on the staged split assignment.
    result = response(gateway)
    result["known_label"] = next(iter(gateway.manifest["intent_to_domain"]))
    return gateway, result


def test_modal_uses_frozen_prototype_score_and_persists_latency(tmp_path):
    gateway, result = gateway_fixture()
    received = []
    gateway.invoke = lambda text: (received.append(text), result)[1]
    prediction = gateway.predict("Only this public utterance")
    assert received == ["Only this public utterance"]
    assert PrototypeOutputDetector().score("", prediction) == .25
    assert prediction.confidence == .97
    repo = SQLiteRepository(tmp_path / "app.db")
    repo.initialize()
    repo.save_prediction(PredictionEvent("one", "2026-09-09", "hello", prediction, .25, True))
    restored = repo.list_prediction_events()[0].prediction
    assert restored.latency_ms == prediction.latency_ms
    assert restored.server_latency_ms == 120
    assert restored.cold_start is True
    with pytest.raises(ValueError, match="missing"):
        PrototypeOutputDetector().score("", replace(prediction, detector_score=None))


@pytest.mark.parametrize("change", [
    {"manifest_sha256": "different"}, {"model_version": "v1"}, {"threshold": .7},
    {"ood_score": float("nan")}, {"explicit_oos_score": 2}, {"server_latency_ms": -1},
    {"prediction_source": "mock"}, {"known_label": "invented"}, {"cold_start": "false"},
])
def test_modal_rejects_incompatible_or_invalid_response(change):
    gateway, result = gateway_fixture()
    gateway.invoke = lambda _: {**result, **change}
    with pytest.raises(RemoteInferenceError):
        gateway.predict("hello")


def test_modal_outage_does_not_persist_a_fake_prediction(tmp_path):
    gateway, _ = gateway_fixture()
    def fail(_):
        raise RuntimeError("secret remote error")
    gateway.invoke = fail
    with pytest.raises(RemoteInferenceError) as error:
        gateway.predict("hello")
    assert "secret" not in str(error.value)


def test_runtime_rejects_corrupted_artifact_without_loading_gpu(tmp_path):
    import json

    (tmp_path / "serving_manifest.json").write_text(json.dumps({"artifact_sha256": {"weights": "bad"}}))
    (tmp_path / "weights").write_text("changed")
    with pytest.raises(ValueError, match="hash"):
        verify_bundle(tmp_path)


def test_modal_configuration_is_consistent():
    container = build_container(ROOT / "configs/modal_runtime.yaml")
    assert container.settings.model.backend == "modal_prototype"
    assert container.settings.paths.database != ROOT / "runtime/experiments/stream-v1-development/app.db"
