from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import HTMLResponse, RedirectResponse

from intent_mlops.bootstrap import build_container
from intent_mlops.config import PROJECT_ROOT
from intent_mlops.deployment.manager import DeploymentManager
from intent_mlops.domain import ModelMetrics
from intent_mlops.evaluation.quality_gate import QualityGate
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.orchestration.retraining import RetrainingOrchestrator
from intent_mlops.registry.factory import build_model_registry
from intent_mlops.training.fake_backend import FakeTrainingBackend

DASHBOARD_PATH = Path(__file__).parents[1] / "dashboard" / "index.html"


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4096)


class PredictResponse(BaseModel):
    event_id: str
    timestamp: str
    domain: str
    intent: str
    confidence: float
    probabilities: dict[str, float]
    ood: bool
    ood_score: float
    model_version: str
    schema_version: str
    latency_ms: float


class CompleteReviewRequest(BaseModel):
    label: str = Field(min_length=1, max_length=256)
    result: str | None = Field(default=None, pattern="^(EXISTING_INTENT|TRUE_OOS|NEW_INTENT)$")


def create_app(config_path: str | None = None) -> FastAPI:
    container = build_container(config_path)
    deployment_manager = DeploymentManager(container.settings.paths.deployment_pointer)
    app = FastAPI(title=container.settings.name, version="0.1.0")
    app.state.container = container
    dashboard_html = DASHBOARD_PATH.read_text(encoding="utf-8")

    @lru_cache(maxsize=1)
    def registry():
        return build_model_registry(container.settings)

    def registry_state() -> dict:
        try:
            backend = registry()
            champion = backend.get_alias("champion")
            candidate = backend.get_alias("candidate")
            return {
                "backend": container.settings.registry.backend,
                "model_name": container.settings.registry.model_name,
                "experiment_id": getattr(backend, "experiment_id", None),
                "available": True,
                "champion": asdict(champion) if champion else None,
                "candidate": asdict(candidate) if candidate else None,
                "versions": backend.list_versions(),
            }
        except Exception:
            logging.getLogger(__name__).exception("Unable to read model registry")
            # A tracking outage must not disable inference or the dashboard.
            return {
                "backend": container.settings.registry.backend,
                "model_name": container.settings.registry.model_name,
                "available": False,
                "error": "Model registry unavailable; check server logs and configuration.",
            }

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/dashboard")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard() -> RedirectResponse:
        return RedirectResponse(os.environ.get("INTENT_DASHBOARD_URL", "http://127.0.0.1:8501"))

    @app.get("/dashboard/legacy", include_in_schema=False)
    async def legacy_dashboard() -> HTMLResponse:
        return HTMLResponse(dashboard_html)

    @app.get("/dashboard/experiments", include_in_schema=False)
    async def dashboard_experiments() -> dict:
        """Expose completed comparisons from this runtime, with verified decision hashes."""
        import hashlib

        path = container.settings.paths.runtime_dir / "completion.json"
        if not path.is_file():
            return {"comparisons": [], "errors": []}
        completion = json.loads(path.read_text())
        comparisons, errors = [], []
        for candidate in completion.get("candidates", []):
            try:
                decision_path = Path(candidate["decision"])
                if not decision_path.is_absolute():
                    decision_path = PROJECT_ROOT / decision_path
                payload = decision_path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != candidate["decision_sha256"]:
                    raise ValueError("Decision hash mismatch")
                comparisons.append({"variant": candidate["variant"], "run_id": candidate["run_id"],
                                    "decision": json.loads(payload)})
            except (OSError, ValueError, KeyError):
                errors.append(f"Không đọc được bằng chứng đã xác minh cho {candidate.get('variant', '?')}")
        return {"comparisons": comparisons, "errors": errors,
                "evaluation_mode": completion.get("evaluation_mode"),
                "policy_frozen": completion.get("policy_frozen")}

    @app.get("/dashboard/state", include_in_schema=False)
    async def dashboard_state() -> dict:
        events = container.repository.list_prediction_events(30)
        reviews = container.repository.list_reviews(30)
        monitoring = container.repository.list_monitoring_windows(10)
        retrain_jobs = container.repository.list_retrain_jobs(10)
        summary_path = container.settings.paths.runtime_dir / "summary.json"
        experiment = json.loads(summary_path.read_text()) if summary_path.is_file() else None
        return {
            "mode": {
                "model_backend": container.settings.model.backend,
                "model_version": container.settings.model.version,
                "schema_version": container.settings.model.schema_version,
                "environment": container.settings.environment,
                "uses_gpu": False,
            },
            "counts": container.repository.counts(),
            "events": [asdict(event) for event in reversed(events)],
            "reviews": reviews,
            "monitoring": monitoring,
            "retrain_jobs": retrain_jobs,
            "deployment": deployment_manager.read(),
            "registry": registry_state(),
            "experiment": experiment,
        }

    @app.post("/dashboard/demo/retrain", include_in_schema=False)
    async def dashboard_demo_retrain() -> dict:
        """Run the local fake backend only; this endpoint can never submit Kaggle."""
        if container.settings.model.backend != "mock":
            raise HTTPException(status_code=409, detail="Mock retraining requires mock mode")
        input_dir = container.settings.paths.runtime_dir / "dashboard_demo_input"
        output_dir = container.settings.paths.runtime_dir / "dashboard_demo_output"
        _prepare_dashboard_demo_input(
            input_dir,
            model_version=container.settings.model.version,
            schema_version=container.settings.model.schema_version,
        )
        demo_settings = container.settings
        demo_deployment = deployment_manager
        if container.settings.registry.backend == "mlflow":
            # Synthetic metrics must never replace the real V0 champion.
            demo_settings = replace(
                container.settings,
                registry=replace(
                    container.settings.registry,
                    model_name=container.settings.registry.model_name + "-demo",
                    experiment_name=(container.settings.registry.experiment_name or "intent")
                    + "-demo",
                ),
            )
            demo_deployment = DeploymentManager(
                container.settings.paths.runtime_dir / "demo_deployment" / "current.json"
            )
        orchestrator = RetrainingOrchestrator(
            repository=container.repository,
            trainer=FakeTrainingBackend(),
            quality_gate=QualityGate(0.02, 0.80, 0.01),
            registry=build_model_registry(demo_settings),
            deployment=demo_deployment,
        )
        champion = ModelMetrics(0.90, 0.93, 0.80, 0.86, 0.91, 0.13, 0.02, 0.0)
        outcome = orchestrator.execute(
            input_dir,
            output_dir,
            champion_metrics=champion,
            trigger_reason="DASHBOARD_MOCK_DEMO",
        )
        return {"demo_mode": True, "uses_gpu": False, "outcome": asdict(outcome)}

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "environment": container.settings.environment,
            "model_backend": container.settings.model.backend,
            "model_version": container.settings.model.version,
            "database": str(container.settings.paths.database),
        }

    @app.post("/predict", response_model=PredictResponse)
    async def predict(request: PredictRequest) -> PredictResponse:
        try:
            event = container.prediction_service.predict(request.text)
        except RemoteInferenceError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        prediction = event.prediction
        return PredictResponse(
            event_id=event.event_id,
            timestamp=event.timestamp,
            domain=prediction.predicted_domain,
            intent=prediction.predicted_intent,
            confidence=prediction.confidence,
            probabilities=prediction.probabilities,
            ood=event.is_ood,
            ood_score=event.ood_score,
            model_version=prediction.model_version,
            schema_version=prediction.schema_version,
            latency_ms=prediction.latency_ms,
        )

    @app.post("/monitoring/run")
    async def run_monitoring() -> dict:
        if container.settings.model.backend == "batch_replay":
            raise HTTPException(status_code=409, detail="Batch monitoring is managed by replay")
        try:
            metrics, reasons = container.monitoring_service.process_latest_window()
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"metrics": asdict(metrics), "trigger_reasons": list(reasons)}

    @app.get("/events")
    async def events(limit: int = 100) -> list[dict]:
        bounded_limit = min(max(limit, 1), 1000)
        return [
            asdict(event) for event in container.repository.list_prediction_events(bounded_limit)
        ]

    @app.get("/reviews")
    async def reviews(limit: int = 100) -> list[dict]:
        bounded_limit = min(max(limit, 1), 1000)
        return container.repository.list_reviews(bounded_limit)

    @app.post("/reviews/{event_id}/complete")
    async def complete_review(event_id: str, request: CompleteReviewRequest) -> dict:
        if container.settings.model.backend == "batch_replay":
            raise HTTPException(status_code=409, detail="Delayed batch reviews are managed by replay")
        completed = container.repository.complete_review(
            event_id=event_id,
            human_label=request.label.strip(),
            reviewed_at=datetime.now(UTC).isoformat(),
            review_result=request.result,
        )
        if not completed:
            raise HTTPException(status_code=404, detail="pending review not found")
        return {
            "event_id": event_id,
            "status": "REVIEWED",
            "human_label": request.label.strip(),
            "review_result": request.result,
        }

    @app.get("/models")
    async def models(limit: int = 100) -> list[dict]:
        bounded_limit = min(max(limit, 1), 1000)
        state = registry_state()
        if not state["available"]:
            raise HTTPException(status_code=503, detail=state["error"])
        return state["versions"][:bounded_limit]

    @app.get("/models/registry")
    async def model_registry() -> dict:
        state = registry_state()
        if not state["available"]:
            raise HTTPException(status_code=503, detail=state["error"])
        return state

    @app.get("/models/current")
    async def current_model() -> dict:
        current = deployment_manager.read()
        if current is None:
            raise HTTPException(status_code=404, detail="no model is currently deployed")
        return current

    return app


def _prepare_dashboard_demo_input(
    directory: Path, *, model_version: str, schema_version: str
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(("train.jsonl", "validation.jsonl", "replay.jsonl")):
        (directory / name).write_text(
            json.dumps(
                {
                    "sample_id": f"dashboard-{index}",
                    "text": "dashboard demo",
                    "label": "demo_intent",
                }
            )
            + "\n",
            encoding="utf-8",
        )
    (directory / "label_schema.json").write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "intents": [{"id": 0, "name": "demo_intent"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (directory / "parent_model.json").write_text(
        json.dumps(
            {
                "base_model": "MOCK/NO_GPU",
                "model_version": model_version,
                "data_version": "dashboard-demo-data",
                "replay_version": "dashboard-demo-replay",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (directory / "training_config.yaml").write_text(
        "strategy: fake_dashboard_demo\nuses_gpu: false\n", encoding="utf-8"
    )


app = create_app(os.getenv("INTENT_MLOPS_CONFIG"))
