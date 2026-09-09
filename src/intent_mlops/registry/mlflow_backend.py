from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from intent_mlops.domain import ModelMetrics, RegisteredModel
from intent_mlops.registry.base import ModelRegistry

MODEL_TAG_KEYS = (
    "source_model_version",
    "stage",
    "transition",
    "promotion_comparison_id",
    "schema_version",
    "data_version",
    "bundle_sha256",
    "promotion_policy_sha256",
    "retrain_policy_sha256",
    "training_policy_sha256",
    "retrain_decision_id",
)


class MLflowModelRegistry(ModelRegistry):
    """Local-first MLflow tracking and candidate/champion model registry."""

    def __init__(
        self,
        tracking_uri: str,
        model_name: str,
        *,
        experiment_name: str | None = None,
        artifact_root: str | Path | None = None,
    ):
        try:
            import mlflow
            from mlflow import MlflowClient
            from mlflow.exceptions import MlflowException
        except ImportError as exc:
            raise RuntimeError(
                "MLflow is not installed. Install the project with the 'mlflow' extra."
            ) from exc

        self.mlflow = mlflow
        self.mlflow_exception = MlflowException
        self.tracking_uri = tracking_uri
        self.model_name = model_name
        self.experiment_name = experiment_name or f"{model_name}-experiments"
        self.artifact_root = Path(artifact_root or "runtime/mlartifacts").resolve()
        self.artifact_root.mkdir(parents=True, exist_ok=True)

        self.mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri)
        self.experiment_id = self._ensure_experiment()
        self._ensure_registered_model()

    def register_candidate(
        self,
        bundle_dir: str | Path,
        metrics: ModelMetrics,
        metadata: dict[str, Any],
    ) -> RegisteredModel:
        bundle = Path(bundle_dir).resolve()
        run_name = str(
            metadata.get("run_name")
            or metadata.get("source_model_version")
            or metadata.get("model_version")
            or bundle.name
        )
        tags = self._tracking_tags(metadata, status="candidate")
        with self.mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=run_name,
            tags=tags,
        ) as run:
            scalar_metadata = {
                key: value
                for key, value in metadata.items()
                if isinstance(value, (str, int, float, bool))
            }
            if scalar_metadata:
                self.mlflow.log_params(scalar_metadata)
            self.mlflow.log_metrics(metrics.to_dict())
            self.mlflow.log_dict(metadata, "lineage/metadata.json")
            self.mlflow.log_artifacts(str(bundle), artifact_path="model_bundle")
            artifact_uri = self.mlflow.get_artifact_uri("model_bundle")
            version = self.client.create_model_version(
                name=self.model_name,
                source=artifact_uri,
                run_id=run.info.run_id,
                tags=self._model_version_tags(metadata, status="candidate"),
                description="Candidate managed by the frozen promotion workflow.",
            )
            self.client.set_registered_model_alias(
                self.model_name,
                "candidate",
                version.version,
            )
            return RegisteredModel(
                version=str(version.version),
                run_id=run.info.run_id,
                artifact_uri=artifact_uri,
                status="candidate",
                metrics=metrics,
                metadata=metadata,
            )

    def log_related_artifacts(
        self,
        model: RegisteredModel,
        artifacts: dict[str, str | Path],
    ) -> None:
        """Attach evaluation/policy evidence to an existing model run."""
        with self.mlflow.start_run(run_id=model.run_id):
            for name, source in artifacts.items():
                path = Path(source).resolve()
                if not path.exists():
                    raise FileNotFoundError(f"related MLflow artifact not found: {path}")
                artifact_path = f"related/{name}"
                if path.is_dir():
                    self.mlflow.log_artifacts(str(path), artifact_path=artifact_path)
                else:
                    self.mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_stream_replay(self, output: Path) -> str:
        """Track development evidence without registering a model or logging request text."""
        from intent_mlops.retraining.evidence import canonical_sha256

        summary = json.loads((output / "summary.json").read_text())
        digest = canonical_sha256(summary)
        existing = self.client.search_runs(
            [self.experiment_id], filter_string=f"tags.replay_sha256 = '{digest}'",
        )
        if existing:
            return existing[0].info.run_id
        with self.mlflow.start_run(
            experiment_id=self.experiment_id, run_name=output.name,
            tags={"component": "stream_replay", "evaluation_mode": "development",
                  "replay_sha256": digest, "prediction_source": summary["prediction_source"]},
        ) as run:
            self.mlflow.log_metrics({
                key: float(value) for key, value in summary.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            })
            for name in ("summary.json", "development_policy.json", "replay_settings.json"):
                self.mlflow.log_artifact(str(output / name), artifact_path="stream_evidence")
            return run.info.run_id

    def log_continual_training(self, bundle: Path) -> str:
        """Track a trained adapter with validation metrics; promotion remains pending."""
        from intent_mlops.inference.batch import sha256_file
        from intent_mlops.training.contracts import ContinualTrainingOutputContract

        metrics, manifest = ContinualTrainingOutputContract().validate(bundle)
        digest = sha256_file(bundle / "adapter" / "adapter_model.safetensors")
        existing = self.client.search_runs(
            [self.experiment_id], filter_string=f"tags.continual_adapter_sha256 = '{digest}'",
        )
        if existing:
            return existing[0].info.run_id
        with self.mlflow.start_run(
            experiment_id=self.experiment_id, run_name=str(manifest["model_version"]),
            tags={"component": "continual_training", "evaluation_mode": "development",
                  "promotion_status": "pending", "continual_adapter_sha256": digest,
                  "source_model_version": str(manifest["model_version"])},
        ) as run:
            self.mlflow.log_metrics({f"validation.{key}": float(value)
                                     for key, value in metrics.items()
                                     if value is not None and key != "forgetting"})
            self.mlflow.set_tag("forgetting_status", "pending_paired_parent_comparison")
            self.mlflow.log_dict(manifest, "lineage/training_manifest.json")
            self.mlflow.log_artifacts(str(bundle), artifact_path="model_bundle")
            return run.info.run_id

    def log_development_decision(self, bundle: Path, promotion: Path) -> RegisteredModel:
        """Attach paired evidence to the training run; never promote exploratory results."""
        from intent_mlops.evaluation.promotion import PromotionEvidence
        from intent_mlops.inference.batch import sha256_file
        from intent_mlops.retraining.evidence import canonical_sha256
        from intent_mlops.training.contracts import ContinualTrainingOutputContract

        validation, manifest = ContinualTrainingOutputContract().validate(bundle)
        evidence = PromotionEvidence.load(promotion / "evidence")
        decision = json.loads((promotion / "decision.json").read_text())
        if (decision["evaluation_mode"] != "policy_development" or decision.get("policy_frozen") is not False
                or evidence.manifest["evaluation_mode"] != "development"):
            raise ValueError("This importer only accepts unfrozen development decisions")
        if (evidence.manifest["candidate_version"] != manifest["model_version"]
                or decision["comparison_id"] != evidence.manifest["comparison_id"]):
            raise ValueError("Decision does not belong to this candidate")
        if decision["estimates"]["evidence_artifact_sha256"] != evidence.artifact_sha256:
            raise ValueError("Evidence changed after the decision")
        lineage = evidence.manifest.get("evaluated_adapter_sha256")
        adapter_hash = sha256_file(bundle / "adapter/adapter_model.safetensors")
        if lineage != adapter_hash:
            raise ValueError("Evidence does not identify the supplied adapter")
        decision_hash = canonical_sha256(decision)
        run_id = self.log_continual_training(bundle)
        previous = self.client.get_run(run_id).data.tags.get("development_decision_sha256")
        if previous and previous != decision_hash:
            raise ValueError("A different decision is already attached to this training run")
        existing = self.find_by_tag("development_decision_sha256", decision_hash)
        if existing is not None:
            return existing

        estimates = decision["estimates"]
        old = estimates["old"]["candidate_macro_f1"]
        new = estimates["new"]["candidate_macro_f1"]["point"]
        metrics = ModelMetrics(
            macro_f1=estimates["combined"]["candidate_macro_f1"], old_intent_f1=old,
            new_intent_f1=new, harmonic_f1=2 * old * new / (old + new) if old + new else 0.0,
            ood_auroc=estimates["ood"]["candidate_auroc"],
            ood_fpr95=estimates["ood"]["candidate_fpr95"],
            forgetting=max(0.0, estimates["old"]["champion_macro_f1"] - old),
            training_time_sec=validation["training_time_sec"],
        )
        outcome = "development_pass" if decision["accepted"] else "rejected"
        metadata = {
            "source_model_version": manifest["model_version"],
            "schema_version": manifest["schema_version"], "data_version": manifest["data_version"],
            "promotion_comparison_id": decision["comparison_id"],
            "promotion_policy_sha256": decision["policy_hash"],
            "training_policy_sha256": manifest["training_policy_sha256"],
            "evaluation_mode": "development", "policy_frozen": False,
            "evaluation_status": outcome, "promotion_reasons": decision["reasons"],
            "detector_artifact_path": "related/paired_promotion/detector",
            "training_manifest": manifest,
        }
        with self.mlflow.start_run(run_id=run_id):
            self.mlflow.log_metrics(metrics.to_dict())
            self.mlflow.log_metrics({f"paired_ood.{key}": float(value)
                                     for key, value in estimates["ood"].items()
                                     if isinstance(value, (int, float))})
            self.mlflow.log_dict(metadata, "lineage/metadata.json")
            self.mlflow.log_artifacts(str(promotion), artifact_path="related/paired_promotion")
            self.mlflow.set_tags({"promotion_status": outcome, "registry_status": "candidate",
                                  "policy_frozen": "false", "development_decision_sha256": decision_hash})
            artifact_uri = self.mlflow.get_artifact_uri("model_bundle")
            version = self.client.create_model_version(
                name=self.model_name, source=artifact_uri, run_id=run_id,
                tags={**self._model_version_tags(metadata, status="candidate"),
                      "evaluation_status": outcome, "development_decision_sha256": decision_hash},
                description="Stage-1 exploratory candidate; champion unchanged. " + "; ".join(decision["reasons"]),
            )
            self.client.set_registered_model_alias(self.model_name, "candidate", version.version)
        return RegisteredModel(str(version.version), run_id, artifact_uri, "candidate", metrics, metadata)

    def log_related_evaluation(
        self,
        model: RegisteredModel,
        name: str,
        metrics: dict[str, Any],
        artifact: str | Path,
    ) -> None:
        """Log an evaluation bundle and searchable numeric metrics on the model run."""
        metric_prefix = name.replace("-", "_")
        numeric_metrics = {
            f"{metric_prefix}.{key}": float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        with self.mlflow.start_run(run_id=model.run_id):
            if numeric_metrics:
                self.mlflow.log_metrics(numeric_metrics)
            self.mlflow.log_dict(metrics, f"related/{name}/metrics.json")
            path = Path(artifact).resolve()
            if not path.is_dir():
                raise NotADirectoryError(f"evaluation bundle is not a directory: {path}")
            self.mlflow.log_artifacts(str(path), artifact_path=f"related/{name}/bundle")

    def promote(self, model: RegisteredModel) -> RegisteredModel:
        previous = self._get_model_version_by_alias("champion")
        if previous is not None and str(previous.version) != model.version:
            self.client.set_model_version_tag(
                self.model_name,
                previous.version,
                "status",
                "archived",
            )
            if previous.run_id:
                self.client.set_tag(previous.run_id, "registry_status", "archived")

        self.client.set_registered_model_alias(self.model_name, "champion", model.version)
        self.client.set_model_version_tag(self.model_name, model.version, "status", "champion")
        self.client.set_tag(model.run_id, "registry_status", "champion")
        return RegisteredModel(
            version=model.version,
            run_id=model.run_id,
            artifact_uri=model.artifact_uri,
            status="champion",
            metrics=model.metrics,
            metadata=model.metadata,
        )

    def promote_version(self, version: str) -> RegisteredModel:
        model_version = self.client.get_model_version(self.model_name, version)
        return self.promote(self._registered_from_version(model_version, status="candidate"))

    def get_alias(self, alias: str) -> RegisteredModel | None:
        version = self._get_model_version_by_alias(alias)
        if version is None:
            return None
        return self._registered_from_version(version, status=alias)

    def find_by_tag(self, key: str, value: str) -> RegisteredModel | None:
        """Resolve an already imported bundle without creating a duplicate run."""
        versions = self.client.search_model_versions(f"name='{self.model_name}'")
        for version in versions:
            if version.tags.get(key) == value:
                return self._registered_from_version(
                    version,
                    status=str(version.tags.get("status", "candidate")),
                )
        return None

    def list_versions(self) -> list[dict[str, Any]]:
        versions = self.client.search_model_versions(f"name='{self.model_name}'")
        return [
            {
                "version": str(version.version),
                "run_id": version.run_id,
                "source": version.source,
                "status": version.tags.get("status", "unknown"),
                "source_model_version": version.tags.get("source_model_version"),
                "evaluation_status": version.tags.get("evaluation_status"),
            }
            for version in sorted(versions, key=lambda item: int(item.version), reverse=True)
        ]

    def _ensure_experiment(self) -> str:
        experiment = self.client.get_experiment_by_name(self.experiment_name)
        if experiment is not None:
            return experiment.experiment_id
        return self.client.create_experiment(
            self.experiment_name,
            artifact_location=self.artifact_root.as_uri(),
            tags={"project": "intent-classification-mlops"},
        )

    def _ensure_registered_model(self) -> None:
        try:
            self.client.get_registered_model(self.model_name)
        except self.mlflow_exception:
            self.client.create_registered_model(
                self.model_name,
                description=(
                    "Qwen3-4B QLoRA intent classifiers managed as candidate/champion aliases."
                ),
                tags={"project": "intent-classification-mlops"},
            )

    def _get_model_version_by_alias(self, alias: str) -> Any | None:
        try:
            return self.client.get_model_version_by_alias(self.model_name, alias)
        except self.mlflow_exception:
            return None

    def _registered_from_version(self, version: Any, *, status: str) -> RegisteredModel:
        run = self.client.get_run(version.run_id)
        return RegisteredModel(
            version=str(version.version),
            run_id=version.run_id,
            artifact_uri=version.source,
            status=status,
            metrics=ModelMetrics(
                **{
                    field: float(run.data.metrics[field])
                    for field in ModelMetrics.__dataclass_fields__
                }
            ),
            metadata=self._load_metadata(version.run_id, dict(run.data.params)),
        )

    def _load_metadata(self, run_id: str, fallback: dict[str, Any]) -> dict[str, Any]:
        try:
            path = self.client.download_artifacts(run_id, "lineage/metadata.json")
            with Path(path).open(encoding="utf-8") as handle:
                value = json.load(handle)
            return value if isinstance(value, dict) else fallback
        except (FileNotFoundError, OSError, ValueError, self.mlflow_exception):
            return fallback

    @staticmethod
    def _tracking_tags(metadata: dict[str, Any], *, status: str) -> dict[str, str]:
        tags = {
            "component": "model_registry",
            "registry_status": status,
        }
        tags.update(
            {key: str(metadata[key]) for key in MODEL_TAG_KEYS if metadata.get(key) is not None}
        )
        return tags

    @staticmethod
    def _model_version_tags(metadata: dict[str, Any], *, status: str) -> dict[str, str]:
        tags = {"status": status}
        tags.update(
            {key: str(metadata[key]) for key in MODEL_TAG_KEYS if metadata.get(key) is not None}
        )
        return tags
