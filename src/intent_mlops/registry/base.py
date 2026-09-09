from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from intent_mlops.domain import ModelMetrics, RegisteredModel


class ModelRegistry(ABC):
    @abstractmethod
    def list_versions(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def register_candidate(
        self,
        bundle_dir: str | Path,
        metrics: ModelMetrics,
        metadata: dict[str, Any],
    ) -> RegisteredModel:
        raise NotImplementedError

    @abstractmethod
    def promote(self, model: RegisteredModel) -> RegisteredModel:
        raise NotImplementedError

    @abstractmethod
    def promote_version(self, version: str) -> RegisteredModel:
        raise NotImplementedError

    @abstractmethod
    def get_alias(self, alias: str) -> RegisteredModel | None:
        raise NotImplementedError
