from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intent_mlops.config import AppSettings, load_settings
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.inference.gateway import (
    BatchReplayOnlyGateway,
    MockModelGateway,
    OpenAICompatibleModelGateway,
    UnavailableModelGateway,
)
from intent_mlops.inference.service import PredictionService
from intent_mlops.monitoring.model_output import ModelOutputOODDetector
from intent_mlops.monitoring.ood import KeywordOODDetector
from intent_mlops.monitoring.window import MonitoringService, TriggerEngine, WindowMonitor


@dataclass(frozen=True)
class AppContainer:
    settings: AppSettings
    repository: SQLiteRepository
    prediction_service: PredictionService
    monitoring_service: MonitoringService


def build_container(config_path: str | Path | None = None, *, allow_unavailable: bool = False) -> AppContainer:
    settings = load_settings(config_path)
    repository = SQLiteRepository(settings.paths.database)
    repository.initialize()

    try:
        gateway, ood_detector = _prediction_dependencies(settings)
    except (ValueError, OSError, KeyError):
        if not allow_unavailable or settings.model.backend == "mock":
            raise
        gateway, ood_detector = UnavailableModelGateway(), KeywordOODDetector()
    prediction_service = PredictionService(
        gateway=gateway,
        ood_detector=ood_detector,
        repository=repository,
        ood_threshold=settings.monitoring.ood_threshold,
    )
    monitoring_service = MonitoringService(
        repository=repository,
        monitor=WindowMonitor(),
        trigger_engine=TriggerEngine(
            minimum_samples=settings.monitoring.minimum_samples,
            ood_rate_threshold=settings.monitoring.ood_rate_threshold,
        ),
        window_size=settings.monitoring.window_size,
    )
    return AppContainer(
        settings=settings,
        repository=repository,
        prediction_service=prediction_service,
        monitoring_service=monitoring_service,
    )


def _prediction_dependencies(settings):
    if settings.model.backend == "mock":
        gateway = MockModelGateway(
            model_version=settings.model.version,
            schema_version=settings.model.schema_version,
        )
        ood_detector = KeywordOODDetector()
    elif settings.model.backend == "batch_replay":
        gateway = BatchReplayOnlyGateway()
        ood_detector = ModelOutputOODDetector()
    elif settings.model.backend == "modal_prototype":
        import os

        from intent_mlops.inference.modal_gateway import (
            DynamicModalGateway,
            ModalPrototypeGateway,
            PrototypeOutputDetector,
        )

        if settings.model.serving_manifest is None:
            raise ValueError("modal_prototype requires serving_manifest")
        gateway = ModalPrototypeGateway(settings.model.serving_manifest, settings.model.modal_app,
                                        timeout_seconds=settings.model.timeout_seconds)
        if (gateway.manifest["model_version"] != settings.model.version
                or gateway.manifest["schema_version"] != settings.model.schema_version
                or gateway.manifest["threshold"] != settings.monitoring.ood_threshold):
            raise ValueError("Local model/threshold configuration differs from frozen serving bundle")
        pointer_env = os.environ.get("LUMA_ACTIVE_SERVING_POINTER")
        if pointer_env:
            gateway = DynamicModalGateway(gateway, Path(pointer_env))
        ood_detector = PrototypeOutputDetector()
    elif settings.model.backend == "openai_compatible":
        required = {
            "endpoint_url": settings.model.endpoint_url,
            "api_key": settings.model.api_key,
            "remote_model": settings.model.remote_model,
            "label_registry": settings.model.label_registry,
            "known_stage": settings.model.known_stage,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError(f"openai_compatible model configuration missing: {', '.join(missing)}")
        gateway = OpenAICompatibleModelGateway(
            endpoint_url=str(settings.model.endpoint_url),
            api_key=str(settings.model.api_key),
            remote_model=str(settings.model.remote_model),
            label_registry_path=settings.model.label_registry,
            known_stage=str(settings.model.known_stage),
            model_version=settings.model.version,
            schema_version=settings.model.schema_version,
            timeout_seconds=settings.model.timeout_seconds,
            max_tokens=settings.model.max_tokens,
            temperature=settings.model.temperature,
            structured_output=settings.model.structured_output,
        )
        ood_detector = ModelOutputOODDetector()
    else:
        raise ValueError(
            f"unsupported model backend {settings.model.backend!r}; "
            "supported values are 'mock', 'batch_replay', 'modal_prototype' and 'openai_compatible'"
        )
    return gateway, ood_detector
