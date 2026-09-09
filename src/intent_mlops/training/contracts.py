from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from intent_mlops.domain import ModelMetrics


class ContractError(ValueError):
    pass


def _require_nonempty_files(root: Path, relative_paths: tuple[str, ...]) -> None:
    missing = []
    for relative in relative_paths:
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(relative)
    if missing:
        raise ContractError(f"missing or empty required files: {', '.join(missing)}")


def _require_files(root: Path, relative_paths: tuple[str, ...]) -> None:
    missing = [relative for relative in relative_paths if not (root / relative).is_file()]
    if missing:
        raise ContractError(f"missing required files: {', '.join(missing)}")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"invalid JSON file: {path}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"JSON object expected: {path}")
    return value


class TrainingInputContract:
    required_files = (
        "train.jsonl",
        "validation.jsonl",
        "replay.jsonl",
        "label_schema.json",
        "parent_model.json",
        "training_config.yaml",
    )

    def validate(self, root: str | Path) -> Path:
        directory = Path(root)
        if not directory.is_dir():
            raise ContractError(f"training input directory does not exist: {directory}")
        _require_files(directory, self.required_files)
        _require_nonempty_files(
            directory,
            tuple(name for name in self.required_files if name != "replay.jsonl"),
        )
        _load_json(directory / "label_schema.json")
        _load_json(directory / "parent_model.json")
        return directory


class TrainingOutputContract:
    required_files = (
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
        "label_schema.json",
        "metrics.json",
        "predictions.parquet",
        "training_manifest.json",
    )
    required_metrics = (
        "macro_f1",
        "old_intent_f1",
        "new_intent_f1",
        "harmonic_f1",
        "ood_auroc",
        "ood_fpr95",
        "forgetting",
        "training_time_sec",
    )
    required_manifest = (
        "base_model",
        "parent_model",
        "data_version",
        "schema_version",
        "strategy",
        "replay_version",
    )

    def validate(self, root: str | Path) -> tuple[ModelMetrics, dict[str, Any]]:
        directory = Path(root)
        if not directory.is_dir():
            raise ContractError(f"training output directory does not exist: {directory}")
        _require_nonempty_files(directory, self.required_files)

        _load_json(directory / "adapter" / "adapter_config.json")
        _load_json(directory / "label_schema.json")
        metrics_data = _load_json(directory / "metrics.json")
        manifest = _load_json(directory / "training_manifest.json")

        # A discriminative PEFT bundle needs an explicit classifier head.  The
        # Qwen V0 bundle predicts canonical labels by constrained generation,
        # so requiring a fake ``head.pt`` would make its artifact misleading.
        if manifest.get("serving_mode", "classifier_head") == "classifier_head":
            _require_nonempty_files(directory, ("classifier/head.pt",))

        missing_metrics = [key for key in self.required_metrics if key not in metrics_data]
        if missing_metrics:
            raise ContractError(f"metrics.json is missing: {', '.join(missing_metrics)}")

        missing_manifest = [key for key in self.required_manifest if key not in manifest]
        if missing_manifest:
            raise ContractError(f"training_manifest.json is missing: {', '.join(missing_manifest)}")

        try:
            metrics = ModelMetrics(
                **{key: float(metrics_data[key]) for key in self.required_metrics}
            )
        except (TypeError, ValueError) as exc:
            raise ContractError("metrics.json contains non-numeric metric values") from exc
        return metrics, manifest


class ContinualTrainingOutputContract:
    """Candidate bundle before the one-shot frozen promotion evaluation.

    OOD and serving metrics are intentionally absent here. Recording sentinel
    values would make an unevaluated candidate look like a measured failure.
    """

    required_files = (
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
        "label_schema.json",
        "metrics.json",
        "predictions.parquet",
        "training_manifest.json",
    )
    required_metrics = (
        "macro_f1",
        "old_intent_f1",
        "new_intent_f1",
        "harmonic_f1",
        "forgetting",
        "training_time_sec",
    )
    required_manifest = (
        "base_model",
        "parent_model",
        "model_version",
        "data_version",
        "schema_version",
        "strategy",
        "replay_version",
        "initialized_from_champion_adapter",
        "promotion_evaluation_performed",
        "ood_metrics_status",
        "training_policy_sha256",
    )

    def validate(self, root: str | Path) -> tuple[dict[str, float], dict[str, Any]]:
        directory = Path(root)
        if not directory.is_dir():
            raise ContractError(f"continual output directory does not exist: {directory}")
        _require_nonempty_files(directory, self.required_files)
        _load_json(directory / "adapter" / "adapter_config.json")
        _load_json(directory / "label_schema.json")
        metrics_data = _load_json(directory / "metrics.json")
        manifest = _load_json(directory / "training_manifest.json")
        missing_metrics = [key for key in self.required_metrics if key not in metrics_data]
        if missing_metrics:
            raise ContractError(f"metrics.json is missing: {', '.join(missing_metrics)}")
        premature_ood = sorted({"ood_auroc", "ood_fpr95"} & set(metrics_data))
        if premature_ood:
            raise ContractError(
                "candidate contains OOD metrics before promotion evaluation: "
                + ", ".join(premature_ood)
            )
        missing_manifest = [key for key in self.required_manifest if key not in manifest]
        if missing_manifest:
            raise ContractError(
                "training_manifest.json is missing: " + ", ".join(missing_manifest)
            )
        if manifest["initialized_from_champion_adapter"] is not True:
            raise ContractError("candidate was not initialized from the champion adapter")
        if manifest["promotion_evaluation_performed"] is not False:
            raise ContractError("training bundle must precede promotion evaluation")
        if manifest["ood_metrics_status"] != "pending_frozen_promotion_evaluation":
            raise ContractError("candidate OOD status is invalid")
        try:
            metrics = {key: float(metrics_data[key]) for key in self.required_metrics}
        except (TypeError, ValueError) as exc:
            raise ContractError("metrics.json contains non-numeric metric values") from exc
        return metrics, manifest
