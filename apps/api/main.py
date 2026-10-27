from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field
from starlette.responses import HTMLResponse, RedirectResponse

from intent_mlops.assistant.http import error_response, install_http
from intent_mlops.assistant.security import IdentityGateway, core_permission
from intent_mlops.bootstrap import build_container
from intent_mlops.config import PROJECT_ROOT
from intent_mlops.deployment.manager import DeploymentManager
from intent_mlops.domain import ModelMetrics
from intent_mlops.evaluation.quality_gate import QualityGate
from intent_mlops.idempotency import IdempotencyConflict, PredictionInProgress
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.orchestration.retraining import RetrainingOrchestrator
from intent_mlops.registry.factory import build_model_registry
from intent_mlops.simulation.live_stream import LiveStreamController
from intent_mlops.support.store import SupportError, SupportStore, fingerprint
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
    server_latency_ms: float | None = None
    cold_start: bool | None = None


class CompleteReviewRequest(BaseModel):
    label: str = Field(min_length=1, max_length=256)
    result: str | None = Field(default=None, pattern="^(EXISTING_INTENT|TRUE_OOS|NEW_INTENT)$")


class StreamStartRequest(BaseModel):
    continuation: bool = False
    review_strategy: str = Field(default="ood", pattern="^(ood|cluster20)$")
    mode: str = Field(default="batch", pattern="^(batch|live)$")
    rate: float = Field(default=1, ge=.1, le=100, allow_inf_nan=False)
    limit: int = Field(default=300, ge=1, le=4000)


class StreamRateRequest(BaseModel):
    rate: float = Field(ge=.1, le=100, allow_inf_nan=False)


def create_app(config_path: str | None = None, *, enable_stream: bool = True) -> FastAPI:
    container = build_container(config_path)
    identity_gateway = IdentityGateway.from_environment(container.settings.environment)
    auth_store = SupportStore(container.repository) if identity_gateway else None
    if identity_gateway:
        identity_gateway.provision(auth_store)
    deployment_manager = DeploymentManager(container.settings.paths.deployment_pointer)
    controller = None

    @asynccontextmanager
    async def lifespan(app):
        yield
        if controller:
            controller.stop()

    app = FastAPI(title=container.settings.name, version="0.1.0", lifespan=lifespan)
    app.state.container = container
    app.state.identity_gateway = identity_gateway

    @app.middleware("http")
    async def protect_core(request, call_next):
        permission = core_permission(request.url.path, request.method)
        if identity_gateway and permission:
            try:
                origin = request.headers.get("origin")
                if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and origin != identity_gateway.config.get("public_origin"):
                    raise SupportError(403, "Nguồn yêu cầu không hợp lệ", "FORBIDDEN")
                authorization = request.headers.get("authorization", "")
                actor = await identity_gateway.authenticate(authorization[7:] if authorization.startswith("Bearer ") else "")
                if permission not in actor["scopes"]:
                    raise SupportError(403, "Không có quyền truy cập API này", "FORBIDDEN")
                request.state.actor = actor
            except SupportError as exc:
                return error_response(request.state.request_id, exc.status, str(exc), exc.code)
        return await call_next(request)

    install_http(app, secure=identity_gateway is not None)
    dashboard_html = DASHBOARD_PATH.read_text(encoding="utf-8")

    @lru_cache(maxsize=1)
    def registry():
        return build_model_registry(container.settings)

    if enable_stream and container.settings.model.backend == "modal_prototype":
        continuation_lock = (PROJECT_ROOT / "configs/champion_continuation_lock.json"
                             if container.settings.model.version != "qwen3-v0-90" else None)
        controller = LiveStreamController(container.settings.paths.runtime_dir,
                                          container.prediction_service.gateway, registry, continuation_lock)
    app.state.stream_controller = controller

    def view_repository():
        return controller.repository if controller and controller.repository else container.repository

    def require_stream():
        if controller is None:
            raise HTTPException(status_code=409, detail="Stream requires a configured Modal backend")
        return controller

    @app.get("/stream/status")
    async def stream_status():
        return {"enabled": controller is not None, **(controller.state() if controller else {})}

    @app.post("/stream/start")
    async def stream_start(request: StreamStartRequest):
        try:
            return require_stream().start(request.mode, request.rate, request.limit, request.review_strategy,
                                          continuation=request.continuation)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/stream/stop")
    async def stream_stop():
        return require_stream().stop()

    @app.post("/stream/rate")
    async def stream_rate(request: StreamRateRequest):
        return require_stream().set_rate(request.rate)

    @app.post("/stream/close")
    async def stream_close():
        try:
            return require_stream().close()
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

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

        path = (container.settings.paths.experiment_reference
                or container.settings.paths.runtime_dir) / "completion.json"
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
        repository = view_repository()
        events = repository.list_prediction_events(30)
        reviews = repository.list_reviews(30)
        monitoring = repository.list_monitoring_windows(10)
        retrain_jobs = repository.list_retrain_jobs(10)
        summary_path = (controller.output if controller and controller.output else
                        container.settings.paths.runtime_dir) / "summary.json"
        experiment = json.loads(summary_path.read_text()) if summary_path.is_file() else None
        stream_state = controller.state() if controller else None
        if stream_state and stream_state.get("session_id"):
            experiment = stream_state
        return {
            "mode": {
                "model_backend": container.settings.model.backend,
                "model_version": container.settings.model.version,
                "schema_version": container.settings.model.schema_version,
                "environment": container.settings.environment,
                "uses_gpu": container.settings.model.backend == "modal_prototype",
                "managed_stream": bool(stream_state and stream_state.get("session_id")),
                "stream_source": stream_state.get("mode") if stream_state else None,
            },
            "stream": {"enabled": True, **stream_state} if stream_state else None,
            "counts": repository.counts(),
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
        if identity_gateway:
            return {"status": "ok"}
        return {
            "status": "ok",
            "environment": container.settings.environment,
            "model_backend": container.settings.model.backend,
            "model_version": container.settings.model.version,
            "database": str(container.settings.paths.database),
        }

    @app.post("/predict", response_model=PredictResponse)
    async def predict(
        request: PredictRequest,
        http_request: Request,
        idempotency_key: Annotated[
            str | None, Header(min_length=1, max_length=128, pattern=r"^[!-~]+$")
        ] = None,
    ) -> PredictResponse:
        if controller and controller.state().get("session_id"):
            raise HTTPException(status_code=409, detail="Close the stream view before manual requests")
        claim = None
        event = None
        if identity_gateway:
            if not idempotency_key:
                raise HTTPException(422, "Idempotency-Key is required")
            actor = http_request.state.actor
            effective_key = "principal:" + fingerprint([actor["id"], idempotency_key])
            event = container.prediction_service.cached_prediction(request.text, idempotency_key=effective_key)
            if event is None:
                claim = auth_store.claim_intake(actor["id"], idempotency_key, request.text)
        else:
            effective_key = idempotency_key
        try:
            if event is None:
                event = await asyncio.to_thread(
                    container.prediction_service.predict, request.text, idempotency_key=effective_key,
                )
        except (IdempotencyConflict, PredictionInProgress):
            raise
        except RemoteInferenceError as exc:
            raise HTTPException(status_code=503, detail="Inference dependency unavailable") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            if claim:
                auth_store.release_intake(actor["id"], idempotency_key, claim)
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
            server_latency_ms=prediction.server_latency_ms,
            cold_start=prediction.cold_start,
        )

    @app.post("/monitoring/run")
    async def run_monitoring() -> dict:
        if (container.settings.model.backend == "batch_replay"
                or controller and controller.state().get("session_id")):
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
            asdict(event) for event in view_repository().list_prediction_events(bounded_limit)
        ]

    @app.get("/reviews")
    async def reviews(limit: int = 100) -> list[dict]:
        bounded_limit = min(max(limit, 1), 1000)
        return view_repository().list_reviews(bounded_limit)

    @app.get("/reviews/queue")
    async def review_queue(
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
        offset: Annotated[int, Query(ge=0)] = 0,
        search: Annotated[str, Query(max_length=200)] = "",
    ) -> dict:
        return view_repository().pending_review_page(limit=limit, offset=offset, search=search.strip())

    @app.get("/reviews/{event_id}/lineage")
    async def review_lineage(event_id: str):
        from intent_mlops.retraining.lineage import event_lineage
        with view_repository()._connect() as c:
            if not c.execute("SELECT 1 FROM prediction_events WHERE id=?", (event_id,)).fetchone():
                raise HTTPException(404, "prediction not found")
            return event_lineage(c, event_id)

    @app.post("/reviews/{event_id}/complete")
    async def complete_review(event_id: str, request: CompleteReviewRequest, http_request: Request) -> dict:
        if (container.settings.model.backend == "batch_replay"
                or controller and controller.state().get("session_id")):
            raise HTTPException(status_code=409, detail="Delayed batch reviews are managed by replay")
        completed = container.repository.complete_review(
            event_id=event_id,
            human_label=request.label.strip(),
            reviewed_at=datetime.now(UTC).isoformat(),
            review_result=request.result,
            reviewed_by=getattr(http_request.state, "actor", {}).get("id"),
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
