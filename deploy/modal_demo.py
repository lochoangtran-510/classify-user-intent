"""Scale-to-zero, authenticated demo. Does not deploy or replace the champion.

All request transactions use an atomic Modal Dict mutex and immutable checkpoints.
Do not clear a stranded mutex until all writer containers have been stopped.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("intent-thesis-demo")
volume = modal.Volume.from_name("intent-thesis-demo-state", create_if_missing=True)
mutex = modal.Dict.from_name("intent-thesis-demo-writer", create_if_missing=True)
secret = modal.Secret.from_name("intent-thesis-demo-auth", required_keys=[
    "INTENT_API_TOKEN", "INTENT_DEMO_PASSWORD"])

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("fastapi==0.116.1", "pydantic==2.13.4", "PyYAML==6.0.3",
                      "httpx==0.28.1", "streamlit==1.63.0", "pandas==2.3.3")
         .env({"PYTHONPATH": "/opt/demo", "INTENT_DEMO_AUTH_REQUIRED": "1"})
         .add_local_python_source("intent_mlops")
         .add_local_dir(ROOT / "apps", "/opt/demo/apps", ignore=["**/__pycache__/**"])
         .add_local_file(ROOT / "configs/base.yaml", "/opt/demo/configs/base.yaml")
         .add_local_file(ROOT / "configs/modal_candidate5_manifest.json", "/opt/demo/manifest.json")
         .add_local_dir(ROOT / "runtime/modal/demo-seed", "/opt/demo/seed"))


@app.function(image=image, volumes={"/persistent": volume}, cpu=0.25, memory=1024,
              min_containers=0, max_containers=1, scaledown_window=15,
              timeout=300, retries=0)
async def transaction(method: str, path: str, query: str, body: bytes, request_id: str | None):
    import hashlib
    import json
    import os
    import tempfile
    from uuid import uuid4

    import httpx
    import yaml

    from intent_mlops.deployment.demo_http import permitted
    from intent_mlops.deployment.demo_store import DemoStore

    def reply(status, detail):
        return {"status": status, "body": json.dumps({"detail": detail}).encode(),
                "content_type": "application/json"}

    if not permitted(method, path):
        return reply(403, "Not available in the isolated demo")
    owner = uuid4().hex
    if not await mutex.put.aio("writer", owner, skip_if_exists=True):
        return reply(503, "Demo is busy or awaiting checkpoint recovery; retry later")
    release = True
    try:
        with tempfile.TemporaryDirectory(prefix="intent-demo-") as temporary:
            root = Path(temporary)
            state = root / "state"
            store = DemoStore(Path("/persistent"), volume.commit, volume.reload)
            # Synchronous storage calls run off the event loop used by Modal.
            import asyncio
            previous = await asyncio.to_thread(store.restore, state, Path("/opt/demo/seed"))
            fingerprint = hashlib.sha256(method.encode() + path.encode() + body).hexdigest()
            receipts_path = state / "receipts.json"
            receipts = json.loads(receipts_path.read_text()) if receipts_path.exists() else {}
            if method == "POST" and request_id:
                if len(request_id) > 128:
                    return reply(400, "Invalid idempotency key")
                if request_id in receipts:
                    receipt = receipts[request_id]
                    if receipt["fingerprint"] != fingerprint:
                        return reply(409, "Idempotency key reused with different input")
                    return {"status": receipt["status"], "body": receipt["body"].encode(),
                            "content_type": receipt["content_type"]}
            raw = yaml.safe_load(Path("/opt/demo/configs/base.yaml").read_text())
            manifest = json.loads(Path("/opt/demo/manifest.json").read_text())
            raw["app"] = {"name": "Intent thesis demo", "environment": "modal-isolated-demo"}
            raw["paths"] = {"runtime_dir": str(state), "database": str(state / "app.db"),
                            "artifact_dir": str(state / "artifacts"),
                            "local_registry": str(state / "registry.json"),
                            "deployment_pointer": str(state / "deployment/current.json")}
            raw["model"] = {"backend": "modal_prototype", "version": manifest["model_version"],
                            "schema_version": manifest["schema_version"],
                            "serving_manifest": "/opt/demo/manifest.json",
                            "modal_app": "intent-candidate5-inference"}
            raw["monitoring"] = {"window_size": 250, "minimum_samples": 250,
                                 "ood_rate_threshold": 0.08, "ood_threshold": manifest["threshold"]}
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump(raw))
            os.environ["INTENT_MLOPS_CONFIG"] = str(config)
            from apps.api.main import create_app
            api = create_app(str(config), enable_stream=False)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),
                                         base_url="http://demo") as client:
                response = await client.request(method, path + ("?" + query if query else ""),
                                                content=body, headers={"Content-Type": "application/json"})
            result = {"status": response.status_code, "body": response.content,
                      "content_type": response.headers.get("content-type", "application/json")}
            if response.status_code < 400 and (method == "POST" or previous is None):
                if method == "POST" and request_id:
                    receipts[request_id] = {**result, "body": response.text, "fingerprint": fingerprint}
                    receipts_path.write_text(json.dumps(receipts))
                # Fail closed after an uncertain commit; never acknowledge an unpersisted write.
                release = False
                await asyncio.to_thread(store.save, state, previous)
                release = True
            return result
    finally:
        if release:
            await mutex.pop.aio("writer", None)


@app.function(image=image, secrets=[secret], cpu=0.125, memory=256,
              min_containers=0, max_containers=1, scaledown_window=15, timeout=360)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def api():
    import os

    from intent_mlops.deployment.demo_http import create_demo_proxy

    return create_demo_proxy(transaction.remote.aio, os.environ["INTENT_API_TOKEN"])


@app.function(image=image, secrets=[secret], cpu=0.25, memory=1024,
              min_containers=0, max_containers=1, scaledown_window=15, timeout=600)
@modal.concurrent(max_inputs=20)
@modal.web_server(8501, startup_timeout=90)
def dashboard():
    import os
    import subprocess

    os.environ["INTENT_API_URL"] = api.get_web_url()
    subprocess.Popen(["python", "-m", "streamlit", "run", "/opt/demo/apps/dashboard/streamlit_app.py",
                      "--server.address=0.0.0.0", "--server.port=8501",
                      "--server.headless=true", "--browser.gatherUsageStats=false"], cwd="/opt/demo")
