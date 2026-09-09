from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intent_mlops.domain import RegisteredModel


class DeploymentManager:
    def __init__(self, pointer_path: str | Path):
        self.pointer_path = Path(pointer_path)

    def promote(self, model: RegisteredModel) -> dict[str, Any]:
        previous = self.read()
        payload = {
            "model_version": model.version,
            "run_id": model.run_id,
            "artifact_uri": model.artifact_uri,
            "schema_version": model.metadata.get("schema_version"),
            "deployed_at": datetime.now(UTC).isoformat(),
            "previous": self._compact(previous),
        }
        self._write(payload)
        return payload

    def rollback(self) -> dict[str, Any]:
        current = self.read()
        if not current or not current.get("previous"):
            raise ValueError("no previous deployment is available")
        previous = dict(current["previous"])
        previous["deployed_at"] = datetime.now(UTC).isoformat()
        previous["previous"] = self._compact(current)
        self._write(previous)
        return previous

    def read(self) -> dict[str, Any] | None:
        if not self.pointer_path.exists():
            return None
        with self.pointer_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _write(self, payload: dict[str, Any]) -> None:
        self.pointer_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.pointer_path.with_suffix(self.pointer_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, self.pointer_path)

    @staticmethod
    def _compact(payload: dict[str, Any] | None) -> dict[str, Any] | None:
        if not payload:
            return None
        return {
            "model_version": payload.get("model_version"),
            "run_id": payload.get("run_id"),
            "artifact_uri": payload.get("artifact_uri"),
            "schema_version": payload.get("schema_version"),
            "deployed_at": payload.get("deployed_at"),
        }
