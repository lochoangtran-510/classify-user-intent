from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.deployment.manager import DeploymentManager
from intent_mlops.domain import (
    LifecycleState,
    ModelMetrics,
    QualityGateDecision,
    RetrainingOutcome,
)
from intent_mlops.evaluation.promotion import FrozenPromotionGate, PromotionDecision
from intent_mlops.evaluation.quality_gate import QualityGate
from intent_mlops.orchestration.state_machine import LifecycleStateMachine
from intent_mlops.registry.base import ModelRegistry
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.lineage import record_candidate, record_deployment, register_snapshot
from intent_mlops.retraining.monitoring import MonitoringBaselineStore
from intent_mlops.retraining.policy import RetrainAction, RetrainDecision
from intent_mlops.training.contracts import (
    ContinualTrainingOutputContract,
    TrainingInputContract,
    TrainingOutputContract,
)
from intent_mlops.training.fake_backend import TrainingBackend


class RetrainingOrchestrator:
    def __init__(
        self,
        repository: SQLiteRepository,
        trainer: TrainingBackend,
        quality_gate: QualityGate | None,
        registry: ModelRegistry,
        deployment: DeploymentManager,
        promotion_gate: FrozenPromotionGate | None = None,
        monitoring_baseline_store: MonitoringBaselineStore | None = None,
        require_retrain_decision: bool = False,
        new_intent_accumulator: NewIntentAccumulatorStore | None = None,
    ):
        self.repository = repository
        self.trainer = trainer
        self.quality_gate = quality_gate
        self.registry = registry
        self.deployment = deployment
        self.promotion_gate = promotion_gate
        self.monitoring_baseline_store = monitoring_baseline_store
        self.require_retrain_decision = require_retrain_decision
        self.new_intent_accumulator = new_intent_accumulator
        self.input_contract = TrainingInputContract()
        self.output_contract = TrainingOutputContract()
        self.continual_output_contract = ContinualTrainingOutputContract()

    def execute(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        champion_metrics: ModelMetrics | None = None,
        trigger_reason: str = "MANUAL_DEMO",
        promotion_evidence_dir: str | Path | None = None,
        retrain_decision: RetrainDecision | None = None,
    ) -> RetrainingOutcome:
        input_path = self.input_contract.validate(input_dir)
        parent = self._read_json(input_path / "parent_model.json")
        schema = self._read_json(input_path / "label_schema.json")
        if self.require_retrain_decision and retrain_decision is None:
            raise ValueError("this orchestrator requires a frozen-policy retrain decision")
        if retrain_decision is not None:
            if retrain_decision.action != RetrainAction.RETRAIN_REQUEST:
                raise ValueError(
                    f"training requires a RETRAIN_REQUEST decision, not {retrain_decision.action}"
                )
            if retrain_decision.champion_version != str(parent.get("model_version", "unknown")):
                raise ValueError("retrain decision does not match the parent champion")
            trigger_reason = ",".join(retrain_decision.reason_codes)
        snapshot_id = (register_snapshot(self.repository, input_path)
                       if (input_path / "promotion_data_manifest.json").exists() else None)
        now = self._now()
        job_id = str(uuid4())
        machine = LifecycleStateMachine(LifecycleState.RETRAIN_QUEUED)

        self.repository.create_retrain_job(
            {
                "job_id": job_id,
                "trigger_reason": trigger_reason,
                "dataset_version": parent.get("data_version", "data-v1"),
                "schema_version": schema.get("schema_version", "schema-v1"),
                "model_parent": parent.get("model_version", "unknown"),
                "strategy": "QLORA",
                "status": machine.state,
                "created_at": now,
                "updated_at": now,
                "retrain_decision_id": (retrain_decision.decision_id if retrain_decision else None),
                "retrain_evidence_sha256": (
                    retrain_decision.evidence_sha256 if retrain_decision else None
                ),
                "retrain_policy_sha256": (
                    retrain_decision.policy_sha256 if retrain_decision else None
                ),
                "retrain_payload_sha256": (
                    retrain_decision.retrain_payload_sha256 if retrain_decision else None
                ),
            }
        )

        try:
            promotion_preflight = None
            if self.promotion_gate is not None:
                promotion_preflight = self.promotion_gate.validate_training_input(input_path)
            machine.transition(LifecycleState.TRAINING)
            self.repository.update_retrain_job(job_id, machine.state, self._now())
            bundle = self.trainer.run(input_path, output_dir)
            if retrain_decision is not None:
                retrain_decision_path = Path(bundle) / "retrain_decision.json"
                retrain_decision_path.write_text(
                    json.dumps(retrain_decision.to_dict(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )

            machine.transition(LifecycleState.EVALUATING)
            self.repository.update_retrain_job(job_id, machine.state, self._now())
            continual_training_metrics: dict[str, float] | None = None
            raw_manifest = self._read_json(Path(bundle) / "training_manifest.json")
            if raw_manifest.get("promotion_evaluation_performed") is False:
                continual_training_metrics, manifest = self.continual_output_contract.validate(
                    bundle
                )
                candidate_metrics = None
            else:
                candidate_metrics, manifest = self.output_contract.validate(bundle)
            if self.promotion_gate is None:
                if self.quality_gate is None:
                    raise ValueError("a legacy or frozen promotion gate is required")
                decision = self.quality_gate.evaluate(candidate_metrics, champion_metrics)
            else:
                evidence_dir = (
                    Path(promotion_evidence_dir)
                    if promotion_evidence_dir is not None
                    else Path(bundle) / "promotion_evidence"
                )
                promotion_decision = self.promotion_gate.evaluate(evidence_dir)
                if candidate_metrics is None:
                    if continual_training_metrics is None:
                        raise RuntimeError("continual training metrics are unavailable")
                    candidate_metrics = _promotion_model_metrics(
                        promotion_decision,
                        continual_training_metrics,
                    )
                    promotion_metrics_path = Path(bundle) / "promotion_metrics.json"
                    promotion_metrics_path.write_text(
                        json.dumps(candidate_metrics.to_dict(), indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                decision_path = Path(bundle) / "promotion_decision.json"
                decision_path.write_text(
                    json.dumps(promotion_decision.to_dict(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                decision = promotion_decision_to_quality_gate(promotion_decision)
                preflight_path = Path(bundle) / "promotion_preflight.json"
                preflight_path.write_text(
                    json.dumps(promotion_preflight, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                manifest = {
                    **manifest,
                    "promotion_policy_id": promotion_decision.policy_id,
                    "promotion_policy_sha256": promotion_decision.policy_hash,
                    "promotion_comparison_id": promotion_decision.comparison_id,
                    "promotion_decision_artifact": str(decision_path.resolve()),
                    "promotion_preflight_artifact": str(preflight_path.resolve()),
                    "promotion_evaluation_performed": True,
                    "ood_metrics_status": "measured_by_frozen_promotion_evaluation",
                }
            if retrain_decision is not None:
                manifest = {
                    **manifest,
                    "retrain_decision_id": retrain_decision.decision_id,
                    "retrain_evidence_sha256": retrain_decision.evidence_sha256,
                    "retrain_policy_sha256": retrain_decision.policy_sha256,
                    "retrain_payload_sha256": retrain_decision.retrain_payload_sha256,
                }

            if not decision.accepted:
                machine.transition(LifecycleState.REJECTED)
                self.repository.update_retrain_job(job_id, machine.state, self._now())
                return RetrainingOutcome(job_id=job_id, status=machine.state, quality_gate=decision)

            if candidate_metrics is None:
                raise RuntimeError("candidate metrics were not finalized")
            candidate = self.registry.register_candidate(bundle, candidate_metrics, manifest)
            if snapshot_id:
                record_candidate(self.repository, snapshot_id, candidate)
            champion = self.registry.promote(candidate)
            deployment = self.deployment.promote(champion)
            record_deployment(self.repository, deployment, target=self.deployment.pointer_path)
            machine.transition(LifecycleState.DEPLOYED)
            self.repository.update_retrain_job(job_id, machine.state, self._now())
            self.repository.archive_other_model_versions(champion.version)
            self.repository.upsert_model_version(champion, self._now())
            if self.monitoring_baseline_store is not None:
                self.monitoring_baseline_store.require_new_baseline(champion.version)
            if self.new_intent_accumulator is not None:
                self.new_intent_accumulator.rollover_after_promotion(
                    new_champion_version=champion.version,
                    promoted_at=self._now(),
                    supported_intents={item["name"] for item in schema["intents"]},
                )
            return RetrainingOutcome(
                job_id=job_id,
                status=machine.state,
                quality_gate=decision,
                registered_model=champion,
                deployment=deployment,
            )
        except Exception as exc:
            if LifecycleState.FAILED in ALLOWED_FAILURES.get(machine.state, set()):
                machine.transition(LifecycleState.FAILED)
            self.repository.update_retrain_job(job_id, LifecycleState.FAILED, self._now(), str(exc))
            raise

    def rollback(self) -> dict:
        current = self.deployment.read()
        if not current or not current.get("previous"):
            raise ValueError("no previous deployment is available")
        previous_version = str(current["previous"]["model_version"])
        champion = self.registry.promote_version(previous_version)
        deployment = self.deployment.rollback()
        record_deployment(self.repository, deployment, target=self.deployment.pointer_path, action="ROLLED_BACK")
        self.repository.archive_other_model_versions(champion.version)
        self.repository.upsert_model_version(champion, self._now())
        return deployment

    @staticmethod
    def _read_json(path: Path) -> dict:
        import json

        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()


ALLOWED_FAILURES = {
    LifecycleState.RETRAIN_QUEUED: {LifecycleState.FAILED},
    LifecycleState.TRAINING: {LifecycleState.FAILED},
    LifecycleState.EVALUATING: {LifecycleState.FAILED},
}


def promotion_decision_to_quality_gate(
    decision: PromotionDecision,
) -> QualityGateDecision:
    return QualityGateDecision(accepted=decision.accepted, reasons=decision.reasons)


def _promotion_model_metrics(
    decision: PromotionDecision,
    training_metrics: dict[str, float],
) -> ModelMetrics:
    estimates = decision.estimates
    old_champion = float(estimates["old"]["champion_macro_f1"])
    old_candidate = float(estimates["old"]["candidate_macro_f1"])
    new_candidate = float(estimates["new"]["candidate_macro_f1"]["point"])
    harmonic = (
        2.0 * old_candidate * new_candidate / (old_candidate + new_candidate)
        if old_candidate + new_candidate
        else 0.0
    )
    return ModelMetrics(
        macro_f1=float(estimates["combined"]["candidate_macro_f1"]),
        old_intent_f1=old_candidate,
        new_intent_f1=new_candidate,
        harmonic_f1=harmonic,
        ood_auroc=float(estimates["ood"]["candidate_auroc"]),
        ood_fpr95=float(estimates["ood"]["candidate_fpr95"]),
        forgetting=max(0.0, old_champion - old_candidate),
        training_time_sec=float(training_metrics["training_time_sec"]),
    )
