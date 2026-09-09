from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.deployment.manager import DeploymentManager
from intent_mlops.domain import ModelMetrics
from intent_mlops.evaluation.quality_gate import QualityGate
from intent_mlops.orchestration.retraining import RetrainingOrchestrator
from intent_mlops.registry.local import LocalModelRegistry
from intent_mlops.training.fake_backend import FakeTrainingBackend


class RetrainingOrchestratorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"
        self._prepare_input()
        self.repository = SQLiteRepository(self.root / "app.db")
        self.repository.initialize()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _prepare_input(self) -> None:
        self.input_dir.mkdir(parents=True)
        for name in ("train.jsonl", "validation.jsonl", "replay.jsonl"):
            (self.input_dir / name).write_text('{"text":"x","label":"intent"}\n')
        (self.input_dir / "label_schema.json").write_text(
            json.dumps({"schema_version": "schema-v2", "intents": []})
        )
        (self.input_dir / "parent_model.json").write_text(
            json.dumps(
                {
                    "base_model": "Qwen/Qwen2.5-3B",
                    "model_version": "v1",
                    "data_version": "data-v2",
                    "replay_version": "replay-v2",
                }
            )
        )
        (self.input_dir / "training_config.yaml").write_text("strategy: qlora\n")

    def _orchestrator(self, trainer: FakeTrainingBackend) -> RetrainingOrchestrator:
        return RetrainingOrchestrator(
            repository=self.repository,
            trainer=trainer,
            quality_gate=QualityGate(0.02, 0.80, 0.01),
            registry=LocalModelRegistry(self.root / "registry.json"),
            deployment=DeploymentManager(self.root / "deployment" / "current.json"),
        )

    @staticmethod
    def _champion() -> ModelMetrics:
        return ModelMetrics(0.90, 0.93, 0.80, 0.86, 0.91, 0.13, 0.02, 2000)

    def test_valid_candidate_is_registered_and_deployed(self) -> None:
        outcome = self._orchestrator(FakeTrainingBackend()).execute(
            self.input_dir,
            self.output_dir,
            self._champion(),
        )

        self.assertEqual(outcome.status, "DEPLOYED")
        self.assertTrue(outcome.quality_gate.accepted)
        self.assertEqual(outcome.registered_model.status, "champion")
        self.assertEqual(self.repository.counts()["retrain_jobs"], 1)
        self.assertEqual(self.repository.counts()["model_versions"], 1)

    def test_weak_candidate_is_rejected(self) -> None:
        weak = ModelMetrics(0.84, 0.86, 0.70, 0.77, 0.80, 0.25, 0.08, 100)
        outcome = self._orchestrator(FakeTrainingBackend(weak)).execute(
            self.input_dir,
            self.output_dir,
            self._champion(),
        )

        self.assertEqual(outcome.status, "REJECTED")
        self.assertFalse(outcome.quality_gate.accepted)
        self.assertEqual(self.repository.counts()["model_versions"], 0)

    def test_rollback_restores_registry_alias_and_deployment_pointer(self) -> None:
        registry = LocalModelRegistry(self.root / "registry.json")
        orchestrator = RetrainingOrchestrator(
            repository=self.repository,
            trainer=FakeTrainingBackend(),
            quality_gate=QualityGate(0.02, 0.80, 0.01),
            registry=registry,
            deployment=DeploymentManager(self.root / "deployment" / "current.json"),
        )
        first = orchestrator.execute(self.input_dir, self.root / "output-v1", self._champion())
        second = orchestrator.execute(self.input_dir, self.root / "output-v2", self._champion())

        restored = orchestrator.rollback()

        self.assertEqual(first.registered_model.version, "1")
        self.assertEqual(second.registered_model.version, "2")
        self.assertEqual(restored["model_version"], "1")
        self.assertEqual(registry.get_alias("champion").version, "1")


if __name__ == "__main__":
    unittest.main()
