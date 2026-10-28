from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"


@dataclass(frozen=True)
class PathSettings:
    runtime_dir: Path
    database: Path
    artifact_dir: Path
    local_registry: Path
    deployment_pointer: Path
    experiment_reference: Path | None = None


@dataclass(frozen=True)
class ModelSettings:
    backend: str
    version: str
    schema_version: str
    endpoint_url: str | None = None
    api_key: str | None = None
    remote_model: str | None = None
    label_registry: Path | None = None
    known_stage: str | None = None
    timeout_seconds: float = 60.0
    max_tokens: int = 80
    temperature: float = 0.0
    structured_output: bool = False
    serving_manifest: Path | None = None
    modal_app: str = "intent-v0-inference"


@dataclass(frozen=True)
class MonitoringSettings:
    window_size: int
    ood_threshold: float
    ood_rate_threshold: float
    minimum_samples: int


@dataclass(frozen=True)
class RegistrySettings:
    backend: str
    model_name: str
    tracking_uri: str
    experiment_name: str
    artifact_root: Path


@dataclass(frozen=True)
class QualityGateSettings:
    max_old_f1_drop: float
    min_new_f1: float
    max_overall_f1_drop: float


@dataclass(frozen=True)
class AppSettings:
    name: str
    environment: str
    paths: PathSettings
    model: ModelSettings
    monitoring: MonitoringSettings
    registry: RegistrySettings
    quality_gate: QualityGateSettings


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_settings(config_path: str | Path | None = None) -> AppSettings:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    path = path.resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    root = path.parent.parent
    app = raw["app"]
    paths = raw["paths"]
    model = raw["model"]
    monitoring = raw["monitoring"]
    registry = raw["registry"]
    quality_gate = raw["quality_gate"]

    return AppSettings(
        name=str(app["name"]),
        environment=str(app["environment"]),
        paths=PathSettings(
            runtime_dir=_resolve_path(root, paths["runtime_dir"]),
            database=_resolve_path(root, paths["database"]),
            artifact_dir=_resolve_path(root, paths["artifact_dir"]),
            local_registry=_resolve_path(root, paths["local_registry"]),
            deployment_pointer=_resolve_path(root, paths["deployment_pointer"]),
            experiment_reference=_optional_path(root, paths, "experiment_reference"),
        ),
        model=ModelSettings(
            backend=str(model["backend"]),
            version=str(model["version"]),
            schema_version=str(model["schema_version"]),
            endpoint_url=_read_environment_value(model, "endpoint_url_env"),
            api_key=_read_environment_value(model, "api_key_env"),
            remote_model=_optional_string(model, "remote_model"),
            label_registry=_optional_path(root, model, "label_registry"),
            known_stage=_optional_string(model, "known_stage"),
            timeout_seconds=float(model.get(
                "timeout_seconds", 300.0 if model["backend"] == "modal_prototype" else 60.0)),
            max_tokens=int(model.get("max_tokens", 80)),
            temperature=float(model.get("temperature", 0.0)),
            structured_output=bool(model.get("structured_output", False)),
            serving_manifest=_optional_path(root, model, "serving_manifest"),
            modal_app=str(model.get("modal_app", "intent-v0-inference")),
        ),
        monitoring=MonitoringSettings(
            window_size=int(monitoring["window_size"]),
            ood_threshold=float(monitoring["ood_threshold"]),
            ood_rate_threshold=float(monitoring["ood_rate_threshold"]),
            minimum_samples=int(monitoring["minimum_samples"]),
        ),
        registry=RegistrySettings(
            backend=str(registry["backend"]),
            model_name=str(registry["model_name"]),
            tracking_uri=_resolve_tracking_uri(root, str(registry["tracking_uri"])),
            experiment_name=str(
                registry.get("experiment_name", f"{registry['model_name']}-experiments")
            ),
            artifact_root=_resolve_path(
                root, str(registry.get("artifact_root", "runtime/mlartifacts"))
            ),
        ),
        quality_gate=QualityGateSettings(
            max_old_f1_drop=float(quality_gate["max_old_f1_drop"]),
            min_new_f1=float(quality_gate["min_new_f1"]),
            max_overall_f1_drop=float(quality_gate["max_overall_f1_drop"]),
        ),
    )


def _optional_string(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    return str(value) if value is not None else None


def _optional_path(root: Path, raw: dict[str, Any], key: str) -> Path | None:
    value = _optional_string(raw, key)
    return _resolve_path(root, value) if value else None


def _read_environment_value(raw: dict[str, Any], key: str) -> str | None:
    variable_name = _optional_string(raw, key)
    if not variable_name:
        return None
    return os.getenv(variable_name)


def _resolve_tracking_uri(root: Path, value: str) -> str:
    prefix = "sqlite:///"
    if not value.startswith(prefix) or value == "sqlite:///:memory:":
        return value
    database = Path(value.removeprefix(prefix))
    if not database.is_absolute():
        database = (root / database).resolve()
    return f"{prefix}{database}"
