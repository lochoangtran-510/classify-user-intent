from __future__ import annotations

from intent_mlops.config import AppSettings
from intent_mlops.registry.base import ModelRegistry
from intent_mlops.registry.local import LocalModelRegistry


def build_model_registry(settings: AppSettings) -> ModelRegistry:
    if settings.registry.backend == "local":
        return LocalModelRegistry(settings.paths.local_registry)
    if settings.registry.backend == "mlflow":
        from intent_mlops.registry.mlflow_backend import MLflowModelRegistry

        return MLflowModelRegistry(
            tracking_uri=settings.registry.tracking_uri,
            model_name=settings.registry.model_name,
            experiment_name=settings.registry.experiment_name,
            artifact_root=settings.registry.artifact_root,
        )
    raise ValueError(f"unsupported registry backend: {settings.registry.backend!r}")
