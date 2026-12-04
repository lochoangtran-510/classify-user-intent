"""Live Registry + Modal GPU promotion pipeline with G5 gate, atomic pointer, and auto-rollback."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.domain import ModelMetrics, RegisteredModel
from intent_mlops.inference.batch import sha256_file
from intent_mlops.registry.base import ModelRegistry
from intent_mlops.retraining.lineage import record_candidate, record_deployment

DEPLOYMENT_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS deployment_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version TEXT NOT NULL,
    run_id TEXT NOT NULL,
    modal_app TEXT NOT NULL,
    serving_manifest TEXT NOT NULL,
    serving_manifest_sha256 TEXT NOT NULL,
    action TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
"""


class PromotionError(RuntimeError):
    """Raised when a candidate fails G1-G5, G5 serving parity, or post-cutover healthcheck."""


class ActiveServingPointer:
    """Atomic pointer (/srv/luma/models/active-serving.json) with one-step rollback."""

    REQUIRED_FIELDS = (
        "model_version",
        "schema_version",
        "modal_app",
        "serving_manifest",
        "serving_manifest_sha256",
        "ood_threshold",
    )

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        for field in self.REQUIRED_FIELDS:
            if field not in payload or payload[field] in (None, ""):
                raise ValueError(f"active-serving pointer missing required field: {field}")
        return payload

    def promote(
        self,
        *,
        model_version: str,
        schema_version: str,
        modal_app: str,
        serving_manifest: str | Path,
        serving_manifest_sha256: str,
        ood_threshold: float,
        run_id: str,
    ) -> dict[str, Any]:
        current = self.read()
        payload = {
            "model_version": model_version,
            "schema_version": schema_version,
            "modal_app": modal_app,
            "serving_manifest": str(serving_manifest),
            "serving_manifest_sha256": serving_manifest_sha256,
            "ood_threshold": float(ood_threshold),
            "run_id": run_id,
            "promoted_at": datetime.now(UTC).isoformat(),
            "previous": self._compact(current),
        }
        self._write(payload)
        return payload

    def rollback(self) -> dict[str, Any]:
        current = self.read()
        if not current or not current.get("previous"):
            raise ValueError("No previous champion available in active-serving pointer")
        restored = dict(current["previous"])
        restored["promoted_at"] = datetime.now(UTC).isoformat()
        restored["previous"] = self._compact(current)
        self._write(restored)
        return restored

    def _write(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def _compact(payload: dict[str, Any] | None) -> dict[str, Any] | None:
        if not payload:
            return None
        return {
            "model_version": payload["model_version"],
            "schema_version": payload["schema_version"],
            "modal_app": payload["modal_app"],
            "serving_manifest": payload["serving_manifest"],
            "serving_manifest_sha256": payload["serving_manifest_sha256"],
            "ood_threshold": payload["ood_threshold"],
            "run_id": payload.get("run_id", ""),
            "promoted_at": payload.get("promoted_at", ""),
        }


@dataclass(frozen=True)
class PromotionResult:
    registered_model: RegisteredModel
    pointer: dict[str, Any]
    modal_app: str


class LivePromotionPipeline:
    """Connects Quality Gates -> Registry (MLflow/Local) -> Modal GPU -> atomic active-serving.json."""

    def __init__(
        self,
        *,
        repository: SQLiteRepository,
        registry: ModelRegistry,
        serving_pointer: ActiveServingPointer,
        deploy_modal_fn: Callable[[Path, str], None] | None = None,
        verify_g5_fn: Callable[[Path, str], None] | None = None,
        healthcheck_fn: Callable[[dict[str, Any]], bool] | None = None,
    ):
        self.repository = repository
        self.registry = registry
        self.serving_pointer = serving_pointer
        self.deploy_modal_fn = deploy_modal_fn
        self.verify_g5_fn = verify_g5_fn
        self.healthcheck_fn = healthcheck_fn
        with self.repository._connect() as c:
            c.executescript(DEPLOYMENT_HISTORY_SCHEMA)

    def _record_history(self, pointer: dict[str, Any], action: str) -> None:
        with self.repository._connect() as c:
            c.execute(
                "INSERT INTO deployment_history "
                "(model_version, run_id, modal_app, serving_manifest, serving_manifest_sha256, action, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    pointer["model_version"],
                    pointer.get("run_id", ""),
                    pointer["modal_app"],
                    pointer["serving_manifest"],
                    pointer["serving_manifest_sha256"],
                    action,
                    datetime.now(UTC).isoformat(),
                ),
            )

    def promote_candidate(
        self,
        *,
        bundle_dir: str | Path,
        manifest_path: str | Path,
        decision_path: str | Path,
        metrics: ModelMetrics,
        modal_app: str | None = None,
        snapshot_id: str | None = None,
        parent_version: str | None = None,
        dataset_version: str | None = None,
    ) -> PromotionResult:
        decision_file = Path(decision_path)
        decision = json.loads(decision_file.read_text(encoding="utf-8"))
        if not decision.get("accepted"):
            raise PromotionError("Refusing to promote a candidate rejected by G1-G5")
        decision_sha = sha256_file(decision_file)
        manifest_file = Path(manifest_path).resolve()
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest_sha = sha256_file(manifest_file)
        app_name = modal_app or f"intent-auto-{decision_sha[:16]}"

        registered = self.registry.register_candidate(
            bundle_dir=Path(bundle_dir),
            metrics=metrics,
            metadata={
                "model_version": manifest["model_version"],
                "schema_version": manifest["schema_version"],
                "decision_sha256": decision_sha,
                "serving_manifest_sha256": manifest_sha,
                "modal_app": app_name,
                "parent_version": parent_version,
                "dataset_version": dataset_version,
            },
        )
        now = datetime.now(UTC).isoformat()
        self.repository.upsert_model_version(registered, now)
        if snapshot_id:
            record_candidate(self.repository, snapshot_id, registered)

        if self.deploy_modal_fn is not None:
            self.deploy_modal_fn(Path(bundle_dir), app_name)
        if self.verify_g5_fn is not None:
            try:
                self.verify_g5_fn(manifest_file, app_name)
            except Exception as exc:
                raise PromotionError(f"G5 serving parity/latency gate failed: {exc}") from exc

        promoted_model = self.registry.promote(registered)
        pointer = self.serving_pointer.promote(
            model_version=manifest["model_version"],
            schema_version=manifest["schema_version"],
            modal_app=app_name,
            serving_manifest=manifest_file,
            serving_manifest_sha256=manifest_sha,
            ood_threshold=float(manifest["threshold"]),
            run_id=promoted_model.run_id,
        )
        if self.healthcheck_fn is not None and not self.healthcheck_fn(pointer):
            if pointer.get("previous"):
                restored = self.serving_pointer.rollback()
                self._record_history(restored, "ROLLED_BACK")
                record_deployment(
                    self.repository,
                    {"run_id": restored.get("run_id", ""), "model_version": restored["model_version"],
                     "deployed_at": restored["promoted_at"]},
                    target=app_name, action="ROLLED_BACK",
                )
            raise PromotionError("Post-cutover healthcheck failed; rolled back active-serving pointer")

        self.repository.upsert_model_version(promoted_model, pointer["promoted_at"])
        self.repository.archive_other_model_versions(promoted_model.version)
        self._record_history(pointer, "PROMOTED")
        record_deployment(
            self.repository,
            {"run_id": promoted_model.run_id, "model_version": promoted_model.version,
             "deployed_at": pointer["promoted_at"]},
            target=app_name, action="PROMOTED",
        )
        return PromotionResult(registered_model=promoted_model, pointer=pointer, modal_app=app_name)

