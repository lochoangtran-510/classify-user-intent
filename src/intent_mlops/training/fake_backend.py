from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from intent_mlops.domain import ModelMetrics
from intent_mlops.training.contracts import TrainingInputContract


class TrainingBackend(ABC):
    @abstractmethod
    def run(self, input_dir: str | Path, output_dir: str | Path) -> Path:
        raise NotImplementedError


class FakeTrainingBackend(TrainingBackend):
    """Produces a valid candidate bundle without a GPU or trained model."""

    def __init__(self, metrics: ModelMetrics | None = None):
        self.metrics = metrics or ModelMetrics(
            macro_f1=0.91,
            old_intent_f1=0.92,
            new_intent_f1=0.86,
            harmonic_f1=0.88899,
            ood_auroc=0.93,
            ood_fpr95=0.11,
            forgetting=0.018,
            training_time_sec=3.0,
        )
        self.input_contract = TrainingInputContract()

    def run(self, input_dir: str | Path, output_dir: str | Path) -> Path:
        input_path = self.input_contract.validate(input_dir)
        output_path = Path(output_dir)
        adapter_dir = output_path / "adapter"
        classifier_dir = output_path / "classifier"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        classifier_dir.mkdir(parents=True, exist_ok=True)

        parent = self._load_json(input_path / "parent_model.json")
        schema = self._load_json(input_path / "label_schema.json")
        manifest = {
            "base_model": parent.get("base_model", "Qwen/Qwen2.5-3B"),
            "parent_model": parent.get("model_version", "mock-v1"),
            "data_version": parent.get("data_version", "data-v1"),
            "schema_version": schema.get("schema_version", "schema-v1"),
            "strategy": "QLORA",
            "replay_version": parent.get("replay_version", "replay-v1"),
            "serving_mode": "classifier_head",
        }

        self._write_json(
            adapter_dir / "adapter_config.json",
            {"r": 16, "lora_alpha": 32, "base_model_name_or_path": manifest["base_model"]},
        )
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"FAKE_ADAPTER_ARTIFACT")
        (classifier_dir / "head.pt").write_bytes(b"FAKE_CLASSIFIER_HEAD")
        self._write_json(output_path / "label_schema.json", schema)
        self._write_json(output_path / "metrics.json", self.metrics.to_dict())
        (output_path / "predictions.parquet").write_bytes(b"FAKE_PARQUET_PLACEHOLDER")
        self._write_json(output_path / "training_manifest.json", manifest)
        return output_path

    @staticmethod
    def _load_json(path: Path) -> dict:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _write_json(path: Path, value: dict) -> None:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
