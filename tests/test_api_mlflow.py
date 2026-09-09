from __future__ import annotations

import asyncio
import importlib.util
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import yaml

from apps.api.main import create_app
from intent_mlops.config import load_settings
from intent_mlops.domain import ModelMetrics
from intent_mlops.registry.factory import build_model_registry
from intent_mlops.simulation.batch_replay import write_json


@pytest.mark.skipif(not importlib.util.find_spec("mlflow"), reason="MLflow extra not installed")
def test_api_reads_mlflow_and_demo_cannot_replace_real_champion(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/mlflow.yaml").read_text())
    for key, value in config["paths"].items():
        config["paths"][key] = str(tmp_path / value)
    config["registry"]["tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    config["registry"]["artifact_root"] = str(tmp_path / "mlartifacts")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    settings = load_settings(path)
    registry = build_model_registry(settings)
    bundle = tmp_path / "bundle"
    write_json(bundle / "training_manifest.json", {"model_version": "real-v0"})
    model = registry.register_candidate(bundle, ModelMetrics(.9, .9, .9, .9, .9, .1, 0, 1),
                                        {"source_model_version": "real-v0"})
    registry.promote(model)
    app = create_app(str(path))

    async def check() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            assert (await client.get("/models")).json()[0]["source_model_version"] == "real-v0"
            state = (await client.get("/dashboard/state")).json()
            assert state["registry"]["champion"]["metadata"]["source_model_version"] == "real-v0"
            assert state["mode"]["model_backend"] == "mock"
            assert (await client.get("/models/current")).status_code == 404
            response = await client.post("/dashboard/demo/retrain", json={})
            assert response.status_code == 200
            assert (await client.get("/models/current")).status_code == 404
            assert len((await client.get("/models")).json()) == 1
    asyncio.run(check())
    assert registry.get_alias("champion").run_id == model.run_id
    demo = build_model_registry(replace(settings, registry=replace(
        settings.registry, model_name=settings.registry.model_name + "-demo",
        experiment_name=settings.registry.experiment_name + "-demo")))
    assert demo.get_alias("champion") is not None

    output = tmp_path / "replay"
    write_json(output / "summary.json", {"prediction_source": "frozen_gpu_batch",
                                         "events_processed": 10})
    write_json(output / "development_policy.json", {"status": "development"})
    write_json(output / "replay_settings.json", {"seed": 42})
    run_id = registry.log_stream_replay(output)
    assert registry.log_stream_replay(output) == run_id
    assert registry.get_alias("champion").run_id == model.run_id
    assert registry.client.get_run(run_id).data.metrics["events_processed"] == 10


def test_registry_outage_does_not_disable_prediction() -> None:
    async def check() -> None:
        with patch("apps.api.main.build_model_registry", side_effect=RuntimeError("offline")):
            app = create_app()
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
                assert (await client.get("/models/registry")).status_code == 503
                assert (await client.get("/health")).status_code == 200
                assert (await client.get("/dashboard/state")).json()["registry"]["available"] is False
    asyncio.run(check())
