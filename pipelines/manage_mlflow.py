from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from intent_mlops.config import load_settings
from intent_mlops.domain import ModelMetrics, RegisteredModel
from intent_mlops.registry.factory import build_model_registry
from intent_mlops.registry.mlflow_backend import MLflowModelRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "mlflow.yaml"
DEFAULT_V0_BUNDLE = PROJECT_ROOT / "runtime" / "kaggle" / "qwen3-v0-90" / "qwen3_v0_90_bundle"
DEFAULT_V0_OOD_BUNDLE = (
    PROJECT_ROOT
    / "runtime"
    / "kaggle"
    / "qwen3-v0-prototype-ood"
    / "qwen3_v0_ood_calibration_bundle"
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def _directory_sha256(directory: Path) -> str:
    if not directory.is_dir():
        raise NotADirectoryError(f"bundle directory not found: {directory}")
    digest = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"bundle directory is empty: {directory}")
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _model_metrics(raw: dict[str, Any]) -> ModelMetrics:
    missing = [field for field in ModelMetrics.__dataclass_fields__ if field not in raw]
    if missing:
        raise ValueError(f"metrics.json is missing required fields: {', '.join(missing)}")
    return ModelMetrics(**{field: float(raw[field]) for field in ModelMetrics.__dataclass_fields__})


def _registry(config: Path) -> MLflowModelRegistry:
    settings = load_settings(config)
    if settings.registry.backend != "mlflow":
        raise ValueError("the selected config must set registry.backend to 'mlflow'")
    registry = build_model_registry(settings)
    if not isinstance(registry, MLflowModelRegistry):
        raise TypeError("MLflow registry could not be initialized")
    return registry


def _model_summary(model: RegisteredModel | None) -> dict[str, Any] | None:
    if model is None:
        return None
    return {
        "version": model.version,
        "run_id": model.run_id,
        "status": model.status,
        "artifact_uri": model.artifact_uri,
        "source_model_version": model.metadata.get("source_model_version"),
    }


def import_v0(args: argparse.Namespace) -> None:
    registry = _registry(args.config)
    bundle = args.bundle.resolve()
    ood_bundle = args.ood_bundle.resolve()
    metrics_raw = _read_json(bundle / "metrics.json")
    training_manifest = _read_json(bundle / "training_manifest.json")
    test_metrics = _read_json(ood_bundle / "test_metrics.json")
    threshold = _read_json(ood_bundle / "threshold.json")
    evaluation_manifest = _read_json(ood_bundle / "evaluation_manifest.json")
    quality_gate = _read_json(ood_bundle / "quality_gate.json")
    bundle_sha256 = _directory_sha256(bundle)

    metadata: dict[str, Any] = {
        "run_name": str(training_manifest.get("model_version", "qwen3-v0-90")),
        "source_model_version": str(training_manifest.get("model_version", "qwen3-v0-90")),
        "stage": str(training_manifest.get("stage", "stage0")),
        "schema_version": str(training_manifest["schema_version"]),
        "data_version": str(training_manifest["data_version"]),
        "base_model": str(training_manifest["base_model"]),
        "bundle_sha256": bundle_sha256,
        "ood_bundle_sha256": _directory_sha256(ood_bundle),
        "registration_role": "initial_champion",
        "promotion_gate_applicable": False,
        "training_manifest": training_manifest,
        "ood_evaluation": {
            "evaluation_manifest": evaluation_manifest,
            "threshold": threshold,
            "test_metrics": test_metrics,
            "historical_quality_gate": quality_gate,
            "note": (
                "Stage 0 initializes the baseline champion. The historical future-intent "
                "check is retained for audit but is not a calibration input or promotion gate."
            ),
        },
    }

    model = registry.find_by_tag("bundle_sha256", bundle_sha256)
    created = model is None
    if model is None:
        model = registry.register_candidate(bundle, _model_metrics(metrics_raw), metadata)
        registry.log_related_evaluation(
            model,
            "prototype_ood",
            test_metrics,
            ood_bundle,
        )
    if args.promote:
        model = registry.promote(model)

    print(
        json.dumps(
            {
                "created": created,
                "model": _model_summary(model),
                "candidate": _model_summary(registry.get_alias("candidate")),
                "champion": _model_summary(registry.get_alias("champion")),
                "tracking_uri": registry.tracking_uri,
                "experiment_name": registry.experiment_name,
            },
            indent=2,
            sort_keys=True,
        )
    )


def status(args: argparse.Namespace) -> None:
    registry = _registry(args.config)
    print(
        json.dumps(
            {
                "tracking_uri": registry.tracking_uri,
                "artifact_root": str(registry.artifact_root),
                "experiment_name": registry.experiment_name,
                "model_name": registry.model_name,
                "aliases": {
                    "candidate": _model_summary(registry.get_alias("candidate")),
                    "champion": _model_summary(registry.get_alias("champion")),
                },
                "versions": registry.list_versions(),
            },
            indent=2,
            sort_keys=True,
        )
    )


def import_continual(args: argparse.Namespace) -> None:
    registry = _registry(args.config)
    run_id = registry.log_continual_training(args.bundle.resolve())
    print(json.dumps({"run_id": run_id, "promotion_status": "pending",
                      "champion_changed": False}, indent=2))


def import_decision(args: argparse.Namespace) -> None:
    registry = _registry(args.config)
    model = registry.log_development_decision(args.bundle.resolve(), args.promotion.resolve())
    print(json.dumps({"model": _model_summary(model),
                      "evaluation_status": model.metadata["evaluation_status"],
                      "reasons": model.metadata["promotion_reasons"],
                      "champion_changed": False}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage the local MLflow tracking registry.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser(
        "import-v0",
        help="Import the trained V0 adapter and OOD evaluation into MLflow.",
    )
    import_parser.add_argument("--bundle", type=Path, default=DEFAULT_V0_BUNDLE)
    import_parser.add_argument("--ood-bundle", type=Path, default=DEFAULT_V0_OOD_BUNDLE)
    import_parser.add_argument(
        "--promote",
        action="store_true",
        help="Assign the champion alias; valid for the initial Stage-0 baseline.",
    )
    import_parser.set_defaults(handler=import_v0)

    status_parser = subparsers.add_parser("status", help="Show MLflow aliases and versions.")
    status_parser.set_defaults(handler=status)
    continual_parser = subparsers.add_parser(
        "import-continual", help="Track a real candidate's validation results before promotion."
    )
    continual_parser.add_argument("--bundle", type=Path, required=True)
    continual_parser.set_defaults(handler=import_continual)
    decision_parser = subparsers.add_parser(
        "import-decision", help="Attach paired development evidence to its training run and register V1."
    )
    decision_parser.add_argument("--bundle", type=Path, required=True)
    decision_parser.add_argument("--promotion", type=Path, required=True)
    decision_parser.set_defaults(handler=import_decision)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
