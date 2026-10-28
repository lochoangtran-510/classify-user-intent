"""Authenticated remote inference with a pinned serving artifact contract."""
from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from intent_mlops.domain import PredictionResult
from intent_mlops.inference.batch import sha256_file
from intent_mlops.inference.gateway import ModelGateway, RemoteInferenceError
from intent_mlops.monitoring.ood import OODDetector


class ModalPrototypeGateway(ModelGateway):
    def __init__(self, manifest_path: Path, app_name: str = "intent-v0-inference",
                 invoke: Callable[[str], dict] | None = None,
                 timeout_seconds: float = 300):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Modal timeout must be finite and positive")
        self.timeout_seconds = timeout_seconds
        self.manifest = json.loads(manifest_path.read_text())
        self.manifest_sha256 = sha256_file(manifest_path)
        self.app_name = app_name
        self.invoke = invoke or self._invoke
        self._remote = None

    def _invoke(self, text: str) -> dict:
        import modal

        if self._remote is None:
            self._remote = modal.Cls.from_name(self.app_name, "V0Classifier",
                                              environment_name="main")()
        async def bounded_prediction():
            # Bound lookup, queueing, cold start and execution together. Cancellation
            # stops waiting locally; Modal may still finish its pure inference call.
            # No retry or background thread may later persist a second prediction.
            return await asyncio.wait_for(
                self._remote.predict.remote.aio(text), timeout=self.timeout_seconds)

        return asyncio.run(bounded_prediction())

    def predict(self, text: str) -> PredictionResult:
        started = perf_counter()
        try:
            result = self.invoke(text)
            elapsed = (perf_counter() - started) * 1000
            for key in ("model_version", "schema_version", "threshold"):
                if result[key] != self.manifest[key]:
                    raise ValueError(f"Serving {key} mismatch")
            if result["manifest_sha256"] != self.manifest_sha256:
                raise ValueError("Serving artifact identity mismatch")
            if result["prediction_source"] != "live_modal_gpu":
                raise ValueError("Expected live GPU inference")
            label = result["known_label"]
            if label not in self.manifest["intent_to_domain"]:
                raise ValueError("Unknown output label")
            score, probability = float(result["ood_score"]), float(result["explicit_oos_score"])
            latency = float(result["server_latency_ms"])
            if (not all(math.isfinite(v) for v in (score, probability, latency))
                    or not 0 <= score <= 2 or not 0 <= probability <= 1 or latency < 0
                    or not isinstance(result["cold_start"], bool)):
                raise ValueError("Invalid inference values")
        except Exception as exc:
            # Never substitute mock outputs or return remote exception contents/credentials.
            raise RemoteInferenceError(
                "Modal inference failed or returned incompatible artifacts; check the service."
            ) from exc
        return PredictionResult(
            predicted_domain=self.manifest["intent_to_domain"][label], predicted_intent=label,
            confidence=1 - probability, probabilities={"known": 1 - probability, "oos": probability},
            model_version=result["model_version"], schema_version=result["schema_version"],
            latency_ms=elapsed, detector_score=score, server_latency_ms=latency,
            cold_start=result["cold_start"],
        )


class PrototypeOutputDetector(OODDetector):
    def score(self, text: str, prediction: PredictionResult) -> float:
        if prediction.detector_score is None:
            raise ValueError("Prototype score missing")
        return prediction.detector_score
