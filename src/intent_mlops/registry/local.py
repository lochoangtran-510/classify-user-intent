from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from intent_mlops.domain import ModelMetrics, RegisteredModel
from intent_mlops.registry.base import ModelRegistry


class LocalModelRegistry(ModelRegistry):
    """Small persistent registry with the same candidate/champion semantics as MLflow."""

    def __init__(self, registry_path: str | Path):
        self.registry_path = Path(registry_path)

    def register_candidate(
        self,
        bundle_dir: str | Path,
        metrics: ModelMetrics,
        metadata: dict[str, Any],
    ) -> RegisteredModel:
        state = self._load()
        version = str(state["next_version"])
        model = RegisteredModel(
            version=version,
            run_id=f"local-{uuid4()}",
            artifact_uri=str(Path(bundle_dir).resolve()),
            status="candidate",
            metrics=metrics,
            metadata=metadata,
        )
        state["next_version"] += 1
        state["versions"].append(self._serialize(model))
        state["aliases"]["candidate"] = version
        self._save(state)
        return model

    def promote(self, model: RegisteredModel) -> RegisteredModel:
        state = self._load()
        version_record = next(
            (record for record in state["versions"] if record["version"] == model.version),
            None,
        )
        if version_record is None:
            raise ValueError(f"model version is not registered: {model.version}")

        previous_champion = state["aliases"].get("champion")
        if previous_champion:
            for record in state["versions"]:
                if record["version"] == previous_champion:
                    record["status"] = "archived"

        version_record["status"] = "champion"
        state["aliases"]["champion"] = model.version
        self._save(state)
        return replace(model, status="champion")

    def promote_version(self, version: str) -> RegisteredModel:
        state = self._load()
        record = next(
            (item for item in state["versions"] if item["version"] == str(version)),
            None,
        )
        if record is None:
            raise ValueError(f"model version is not registered: {version}")
        return self.promote(self._deserialize(record))

    def get_alias(self, alias: str) -> RegisteredModel | None:
        state = self._load()
        version = state["aliases"].get(alias)
        if version is None:
            return None
        record = next(item for item in state["versions"] if item["version"] == version)
        return self._deserialize(record)

    def list_versions(self) -> list[dict[str, Any]]:
        return list(reversed(self._load()["versions"]))

    def _load(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"next_version": 1, "aliases": {}, "versions": []}
        with self.registry_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _save(self, state: dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.registry_path.with_suffix(self.registry_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, self.registry_path)

    @staticmethod
    def _serialize(model: RegisteredModel) -> dict[str, Any]:
        return {
            "version": model.version,
            "run_id": model.run_id,
            "artifact_uri": model.artifact_uri,
            "status": model.status,
            "metrics": model.metrics.to_dict(),
            "metadata": model.metadata,
        }

    @staticmethod
    def _deserialize(record: dict[str, Any]) -> RegisteredModel:
        return RegisteredModel(
            version=record["version"],
            run_id=record["run_id"],
            artifact_uri=record["artifact_uri"],
            status=record["status"],
            metrics=ModelMetrics(**record["metrics"]),
            metadata=record["metadata"],
        )
