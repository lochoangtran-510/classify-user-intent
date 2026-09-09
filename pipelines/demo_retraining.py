from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from intent_mlops.config import load_settings
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.deployment.manager import DeploymentManager
from intent_mlops.domain import ModelMetrics
from intent_mlops.evaluation.quality_gate import QualityGate
from intent_mlops.orchestration.retraining import RetrainingOrchestrator
from intent_mlops.registry.factory import build_model_registry
from intent_mlops.training.fake_backend import FakeTrainingBackend


def _write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def prepare_demo_input(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "validation.jsonl", "replay.jsonl"):
        (directory / name).write_text('{"text":"demo","label":"demo_intent"}\n', encoding="utf-8")
    _write_json(
        directory / "label_schema.json",
        {"schema_version": "schema-v2", "intents": [{"id": 0, "name": "demo_intent"}]},
    )
    _write_json(
        directory / "parent_model.json",
        {
            "base_model": "Qwen/Qwen2.5-3B",
            "model_version": "mock-v1",
            "data_version": "data-v2",
            "replay_version": "replay-v2",
        },
    )
    (directory / "training_config.yaml").write_text(
        "strategy: qlora\nlora_rank: 16\n",
        encoding="utf-8",
    )


def main() -> None:
    settings = load_settings()
    settings.paths.runtime_dir.mkdir(parents=True, exist_ok=True)
    input_dir = settings.paths.runtime_dir / "demo_training_input"
    output_dir = settings.paths.runtime_dir / "demo_training_output"
    prepare_demo_input(input_dir)

    repository = SQLiteRepository(settings.paths.database)
    repository.initialize()
    orchestrator = RetrainingOrchestrator(
        repository=repository,
        trainer=FakeTrainingBackend(),
        quality_gate=QualityGate(
            max_old_f1_drop=settings.quality_gate.max_old_f1_drop,
            min_new_f1=settings.quality_gate.min_new_f1,
            max_overall_f1_drop=settings.quality_gate.max_overall_f1_drop,
        ),
        registry=build_model_registry(settings),
        deployment=DeploymentManager(settings.paths.deployment_pointer),
    )
    champion_metrics = ModelMetrics(
        macro_f1=0.90,
        old_intent_f1=0.93,
        new_intent_f1=0.80,
        harmonic_f1=0.86,
        ood_auroc=0.91,
        ood_fpr95=0.13,
        forgetting=0.02,
        training_time_sec=2000,
    )
    outcome = orchestrator.execute(input_dir, output_dir, champion_metrics)
    print(json.dumps(asdict(outcome), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
