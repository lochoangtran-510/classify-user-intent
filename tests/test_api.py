from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from apps.api.main import create_app


class APITest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        config = root / "config.yaml"
        config.write_text(
            f"""
app:
  name: intent-mlops-test
  environment: test
paths:
  runtime_dir: {root / "runtime"}
  database: {root / "runtime" / "app.db"}
  artifact_dir: {root / "artifacts"}
  local_registry: {root / "runtime" / "registry.json"}
  deployment_pointer: {root / "runtime" / "deployment" / "current.json"}
model:
  backend: mock
  version: mock-test
  schema_version: schema-test
monitoring:
  window_size: 4
  ood_threshold: 0.70
  ood_rate_threshold: 0.25
  minimum_samples: 2
registry:
  backend: local
  model_name: intent-classifier-test
  tracking_uri: http://127.0.0.1:5000
quality_gate:
  max_old_f1_drop: 0.02
  min_new_f1: 0.80
  max_overall_f1_drop: 0.01
""".strip()
            + "\n",
            encoding="utf-8",
        )
        self.app = create_app(str(config))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_health_and_prediction_contract(self) -> None:
        asyncio.run(self._health_and_prediction_contract())

    def test_monitoring_endpoint(self) -> None:
        asyncio.run(self._monitoring_endpoint())

    def test_dashboard_exposes_live_system_state(self) -> None:
        asyncio.run(self._dashboard_exposes_live_system_state())

    async def _health_and_prediction_contract(self) -> None:
        async with self._client() as client:
            health = await client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["model_version"], "mock-test")

            response = await client.post(
                "/predict",
                json={"text": "I want to connect my crypto wallet"},
            )
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertTrue(body["ood"])
            self.assertEqual(body["model_version"], "mock-test")
            self.assertIn("probabilities", body)

            reviews = (await client.get("/reviews")).json()
            self.assertEqual(len(reviews), 1)
            self.assertEqual(reviews[0]["reason"], "OOD")

            completed = await client.post(
                f"/reviews/{body['event_id']}/complete",
                json={"label": "crypto_wallet"},
            )
            self.assertEqual(completed.status_code, 200)
            self.assertEqual(completed.json()["status"], "REVIEWED")
            reviews = (await client.get("/reviews")).json()
            self.assertEqual(reviews[0]["human_label"], "crypto_wallet")
            self.assertEqual(reviews[0]["status"], "REVIEWED")

            current = await client.get("/models/current")
            self.assertEqual(current.status_code, 404)

    async def _monitoring_endpoint(self) -> None:
        async with self._client() as client:
            for text in ("cancel my transfer", "pay with bitcoin"):
                await client.post("/predict", json={"text": text})

            response = await client.post("/monitoring/run")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["metrics"]["trigger_status"], "DRIFT_ALERT")

    async def _dashboard_exposes_live_system_state(self) -> None:
        async with self._client() as client:
            dashboard = await asyncio.wait_for(client.get("/dashboard"), timeout=3)
            self.assertEqual(dashboard.status_code, 307)
            self.assertEqual(dashboard.headers["location"], "http://127.0.0.1:8501")
            legacy = await client.get("/dashboard/legacy")
            self.assertIn("Intent MLOps, đang chạy", legacy.text)

            await asyncio.wait_for(
                client.post("/predict", json={"text": "pay with bitcoin"}), timeout=3
            )
            state = await asyncio.wait_for(client.get("/dashboard/state"), timeout=3)
            self.assertEqual(state.status_code, 200)
            body = state.json()
            self.assertEqual(body["mode"]["model_backend"], "mock")
            self.assertEqual(body["counts"]["prediction_events"], 1)
            self.assertTrue(body["events"][0]["is_ood"])
            self.assertEqual((await client.get("/reviews")).json()[0]["text"], "pay with bitcoin")
            runtime = self.app.state.container.settings.paths.runtime_dir
            decision_path = runtime / "decision.json"
            decision_path.write_text('{"accepted":false}')
            (runtime / "completion.json").write_text(json.dumps({"candidates": [{
                "variant": "R10", "run_id": "fixture", "decision": str(decision_path),
                "decision_sha256": hashlib.sha256(decision_path.read_bytes()).hexdigest(),
            }]}))
            comparisons = (await client.get("/dashboard/experiments")).json()
            self.assertFalse(comparisons["comparisons"][0]["decision"]["accepted"])
            decision_path.write_text('{"accepted":true}')
            comparisons = (await client.get("/dashboard/experiments")).json()
            self.assertFalse(comparisons["comparisons"])
            self.assertEqual(len(comparisons["errors"]), 1)

            retrain = await asyncio.wait_for(
                client.post("/dashboard/demo/retrain", json={}), timeout=3
            )
            self.assertEqual(retrain.status_code, 200)
            self.assertFalse(retrain.json()["uses_gpu"])
            self.assertEqual(retrain.json()["outcome"]["status"], "DEPLOYED")
            refreshed = (await asyncio.wait_for(client.get("/dashboard/state"), timeout=3)).json()
            self.assertEqual(refreshed["retrain_jobs"][0]["status"], "DEPLOYED")
            self.assertIsNotNone(refreshed["deployment"])

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://test",
        )


if __name__ == "__main__":
    unittest.main()
