"""Opt-in live Modal check through Luma HTTP handlers, using a disposable database.

Run with --live; invokes three synthetic English requests, never customer data.
Does not deploy, promote, train, or change the website database.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

import httpx
import yaml

from apps.assistant.main import create_assistant_app
from intent_mlops.assistant.operations import sha256
from intent_mlops.config import PROJECT_ROOT

SAMPLES = [
    ("What is my account balance?", "SUPPORTED", "balance"),
    ("I lost my credit card.", "SUPPORTED", "lost_card"),
    ("Explain quantum entanglement.", "REJECTED", "manual"),
]


def isolated_config(directory):
    """Use the actual release model contract with private, disposable app state."""
    root = Path(directory)
    config = yaml.safe_load((PROJECT_ROOT / "configs/assistant_modal.yaml").read_text())
    config["app"]["environment"] = "test"
    config["paths"] = {key: str(root / key) for key in config["paths"]}
    config["model"]["serving_manifest"] = str(PROJECT_ROOT / "configs/assistant_modal_manifest.json")
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


async def check(config_path):
    app = create_assistant_app(config_path, demo_login=True)
    model = app.state.container.settings.model
    results = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        ready = (await client.get("/ready")).json()
        assert ready["inference"]["status"] == "ready", ready
        login = await client.post("/assistant/api/demo/login", json={"profile_id": "customer-linh"})
        login.raise_for_status()
        auth = {"Authorization": "Bearer " + login.json()["access_token"]}
        for index, (text, kind, flow) in enumerate(SAMPLES):
            headers = {**auth, "Idempotency-Key": f"modal-check-{index}"}
            response = await client.post("/assistant/api/requests", headers=headers, json={"text": text})
            response.raise_for_status()
            body = response.json()
            assert body["routing"]["kind"] == kind and body["routing"]["flow"] == flow, body
            retry = await client.post("/assistant/api/requests", headers=headers, json={"text": text})
            assert retry.json() == body
            results.append({"routing": body["routing"]["kind"], "flow": body["routing"]["flow"]})
        events = app.state.container.repository.list_prediction_events()
        assert len(events) == len(SAMPLES)
        assert all(e.prediction.model_version == model.version for e in events)
        assert all(e.prediction.server_latency_ms is not None for e in events)
    # Reusing the receipt after restart must not call Modal again.
    restarted = create_assistant_app(config_path, demo_login=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="http://test") as client:
        retry = await client.post("/assistant/api/requests", headers=headers, json={"text": text})
        assert retry.json() == body
    assert len(restarted.state.container.repository.list_prediction_events()) == len(SAMPLES)
    return {"status": "passed", "modal_app": model.modal_app, "model_version": model.version,
            "manifest_sha256": sha256(model.serving_manifest), "requests": results,
            "predictions": len(events), "retry_and_restart_receipts": "passed",
            "latency_ms": [e.prediction.latency_ms for e in events],
            "cold_start": [e.prediction.cold_start for e in events]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Explicitly allow three GPU calls")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.live:
        parser.error("--live is required to call GPU inference")
    if args.output.exists():
        parser.error("Choose a new output path; existing evidence is not overwritten")
    if os.getenv("LUMA_OIDC_CONFIG") or os.getenv("LUMA_GATEWAY_CONFIG"):
        parser.error("Run the isolated check outside the website identity environment")
    os.environ["LUMA_MODEL_MANIFEST_SHA256"] = sha256(PROJECT_ROOT / "configs/assistant_modal_manifest.json")
    with tempfile.TemporaryDirectory(prefix="luma-modal-check-") as directory:
        report = asyncio.run(check(isolated_config(directory)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
