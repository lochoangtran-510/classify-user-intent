from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from intent_mlops.domain import ModelMetrics
from intent_mlops.registry.mlflow_backend import MLflowModelRegistry


@unittest.skipUnless(importlib.util.find_spec("mlflow"), "MLflow extra is not installed")
class MLflowRegistryTest(unittest.TestCase):
    def test_candidate_can_be_promoted_and_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            bundle.mkdir()
            (bundle / "training_manifest.json").write_text('{"strategy":"QLORA"}\n')
            metrics = ModelMetrics(0.91, 0.92, 0.86, 0.889, 0.93, 0.11, 0.018, 3.0)
            registry = MLflowModelRegistry(
                tracking_uri=f"sqlite:///{root / 'mlflow.db'}",
                model_name="intent-classifier-test",
                experiment_name="clinc-test",
                artifact_root=root / "artifacts",
            )

            candidate = registry.register_candidate(
                bundle,
                metrics,
                {
                    "source_model_version": "qwen-test-v1",
                    "schema_version": "schema-v2",
                    "data_version": "data-v2",
                    "bundle_sha256": "bundle-v1",
                    "lineage": {"parent": "qwen-test-v0"},
                },
            )
            evaluation = root / "evaluation"
            evaluation.mkdir()
            (evaluation / "threshold.json").write_text('{"threshold":0.1}\n')
            registry.log_related_evaluation(
                candidate,
                "prototype_ood",
                {"ood_f1": 0.88, "accepted": True},
                evaluation,
            )
            champion = registry.promote(candidate)
            resolved = registry.get_alias("champion")

            self.assertEqual(champion.status, "champion")
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.version, champion.version)
            self.assertAlmostEqual(resolved.metrics.new_intent_f1, 0.86)
            self.assertEqual(resolved.metadata["lineage"]["parent"], "qwen-test-v0")
            self.assertEqual(
                registry.find_by_tag("bundle_sha256", "bundle-v1").version,
                candidate.version,
            )
            run = registry.client.get_run(candidate.run_id)
            self.assertAlmostEqual(run.data.metrics["prototype_ood.ood_f1"], 0.88)

            bundle_v2 = root / "bundle-v2"
            bundle_v2.mkdir()
            (bundle_v2 / "training_manifest.json").write_text('{"strategy":"QLORA"}\n')
            next_candidate = registry.register_candidate(
                bundle_v2,
                metrics,
                {
                    "source_model_version": "qwen-test-v2",
                    "bundle_sha256": "bundle-v2",
                },
            )
            registry.promote(next_candidate)
            versions = {item["version"]: item for item in registry.list_versions()}
            self.assertEqual(versions[candidate.version]["status"], "archived")
            self.assertEqual(versions[next_candidate.version]["status"], "champion")
            self.assertEqual(registry.get_alias("champion").version, next_candidate.version)


if __name__ == "__main__":
    unittest.main()
