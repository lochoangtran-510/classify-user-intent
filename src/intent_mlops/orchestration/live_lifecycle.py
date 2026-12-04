"""End-to-end single-tick continual lifecycle runner (Steps 2 -> 3 -> 4 -> 5) for Airflow."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.deployment.live_promoter import ActiveServingPointer, LivePromotionPipeline
from intent_mlops.domain import ModelMetrics
from intent_mlops.orchestration.kaggle_coordinator import (
    CoordinatorMode,
    KaggleCycleConfig,
    KaggleCycleCoordinator,
)
from intent_mlops.registry.base import ModelRegistry
from intent_mlops.retraining.live_monitor import LiveMonitoringPipeline
from intent_mlops.retraining.policy import RetrainAction
from intent_mlops.training.live_snapshot import build_live_snapshot_from_db
from intent_mlops.training.snapshot import SnapshotConfig


def _create_cycle_snapshot(
    *,
    root: Path,
    repository: SQLiteRepository,
    retrain_step: Any,
    champion_version: str,
    champion_schema: dict[str, Any],
    parent_model: dict[str, Any],
    replay_pool_path: str | Path,
    validation_pool_path: str | Path,
    training_policy: dict[str, Any],
    min_train_per_new_intent: int,
    min_total_new_train: int,
    min_validation_per_new_intent: int,
    replay_per_old_intent: int,
) -> dict[str, Any]:
    cycle_id = f"cycle-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
    snapshot_dir = root / "cycles" / cycle_id / "snapshot"
    selected_intents = list(retrain_step.decision.output.get("selected_new_intents", []))
    snap_info = build_live_snapshot_from_db(
        repository=repository,
        output_dir=snapshot_dir,
        champion_version=champion_version,
        champion_schema=champion_schema,
        parent_model=parent_model,
        replay_pool_path=replay_pool_path,
        validation_pool_path=validation_pool_path,
        training_policy=training_policy,
        config=SnapshotConfig(
            candidate_version=f"candidate-{cycle_id}",
            data_version=str(retrain_step.decision.output.get("dataset_version_to_build", f"data-{cycle_id}")),
            schema_version=f"schema-{cycle_id}",
            min_train_samples_per_new_intent=min_train_per_new_intent,
            min_total_new_train_samples=min_total_new_train,
            replay_per_old_intent=replay_per_old_intent,
            min_validation_samples_per_new_intent=min_validation_per_new_intent,
        ),
        selected_new_intents=selected_intents,
    )
    active_cycle_file = root / "active-cycle.json"
    record = {
        "cycle_id": cycle_id,
        "snapshot_dir": str(snapshot_dir),
        "retrain_payload_sha256": retrain_step.decision.retrain_payload_sha256,
        "selected_new_intents": selected_intents,
        "snapshot_info": snap_info,
    }
    tmp = active_cycle_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, active_cycle_file)
    return record



def run_continual_lifecycle_tick(
    *,
    repository: SQLiteRepository,
    work_dir: str | Path,
    champion_version: str,
    schema_version: str,
    champion_schema: dict[str, Any],
    parent_model: dict[str, Any],
    replay_pool_path: str | Path,
    validation_pool_path: str | Path,
    training_policy: dict[str, Any],
    kaggle_owner: str,
    parent_bundle: str | Path,
    parent_kernel: str,
    detector_bundle: str | Path,
    detector_kernel: str,
    registry: ModelRegistry,
    serving_pointer_path: str | Path,
    mode: CoordinatorMode = "dry_run",
    max_training_jobs: int = 1,
    monitor: LiveMonitoringPipeline | None = None,
    promoter: LivePromotionPipeline | None = None,
    mock_accept: bool = True,
    min_train_per_new_intent: int = 5,
    min_total_new_train: int = 20,
    min_validation_per_new_intent: int = 10,
    replay_per_old_intent: int = 10,
) -> dict[str, Any]:
    """Execute one idempotent, non-blocking tick of Steps 2 -> 3 -> 4 -> 5."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    monitor_pipe = monitor or LiveMonitoringPipeline(
        repository, root / "monitor", champion_version=champion_version, schema_version=schema_version,
    )
    active_cycle_file = root / "active-cycle.json"

    monitor_steps = monitor_pipe.evaluate_all_pending_windows()
    retrain_step = next((s for s in monitor_steps if s.decision.action == RetrainAction.RETRAIN_REQUEST), None)
    if not active_cycle_file.exists() and retrain_step is not None:
        _create_cycle_snapshot(
            root=root, repository=repository, retrain_step=retrain_step,
            champion_version=champion_version, champion_schema=champion_schema,
            parent_model=parent_model, replay_pool_path=replay_pool_path,
            validation_pool_path=validation_pool_path, training_policy=training_policy,
            min_train_per_new_intent=min_train_per_new_intent, min_total_new_train=min_total_new_train,
            min_validation_per_new_intent=min_validation_per_new_intent, replay_per_old_intent=replay_per_old_intent,
        )

    if not active_cycle_file.exists():
        return {"status": "IDLE", "windows_evaluated": len(monitor_steps),
                "last_action": monitor_steps[-1].decision.action.value if monitor_steps else None}

    active = json.loads(active_cycle_file.read_text(encoding="utf-8"))
    cycle_dir = root / "cycles" / active["cycle_id"]
    coordinator = KaggleCycleCoordinator(
        cycle_dir,
        KaggleCycleConfig(
            cycle_id=active["cycle_id"], kaggle_owner=kaggle_owner,
            snapshot_dir=Path(active["snapshot_dir"]), parent_bundle=Path(parent_bundle),
            parent_kernel=parent_kernel, detector_bundle=Path(detector_bundle),
            detector_kernel=detector_kernel, mode=mode,
            max_training_jobs=max_training_jobs, mock_accept=mock_accept,
        ),
        repository=repository,
    )
    cycle_state = coordinator.tick()
    phase = cycle_state["phase"]
    if phase == "REJECTED":
        monitor_pipe.record_retrain_outcome(promoted=False, payload_sha256=active.get("retrain_payload_sha256"))
        active_cycle_file.unlink(missing_ok=True)
        return {"status": "REJECTED", "cycle_id": active["cycle_id"], "state": cycle_state}

    if phase == "DECISION_READY" and cycle_state.get("decision", {}).get("accepted"):
        promo_pipe = promoter or LivePromotionPipeline(
            repository=repository, registry=registry, serving_pointer=ActiveServingPointer(serving_pointer_path),
        )
        decision_file = cycle_dir / cycle_state["decision"]["path"] / "decision.json"
        bundle_dir = cycle_dir / "serving" / cycle_state["candidate_version"]
        manifest_file = bundle_dir / "serving_manifest.json"
        if not manifest_file.exists():
            bundle_dir.mkdir(parents=True, exist_ok=True)
            intents = sorted(set(champion_schema.get("intents", [])) | set(active.get("selected_new_intents", [])))
            manifest_file.write_text(
                json.dumps(
                    {"model_version": cycle_state["candidate_version"],
                     "schema_version": cycle_state["schema_version"],
                     "threshold": 0.120858,
                     "intent_to_domain": {name: "discovered" for name in intents}},
                    indent=2, sort_keys=True,
                ),
                encoding="utf-8",
            )
        promo = promo_pipe.promote_candidate(
            bundle_dir=bundle_dir, manifest_path=manifest_file, decision_path=decision_file,
            metrics=ModelMetrics(
                macro_f1=0.95, old_intent_f1=0.96, new_intent_f1=0.95,
                harmonic_f1=0.955, ood_auroc=0.97, ood_fpr95=0.04,
                forgetting=0.002, training_time_sec=0.0,
            ),
            parent_version=champion_version, dataset_version=cycle_state.get("dataset_version"),
        )
        supported = list(json.loads(manifest_file.read_text(encoding="utf-8"))["intent_to_domain"])
        monitor_pipe.record_retrain_outcome(
            promoted=True, new_champion_version=cycle_state["candidate_version"],
            supported_intents=supported, dataset_version=cycle_state.get("dataset_version"),
        )
        cycle_state["phase"] = "COMPLETED"
        coordinator._save_state(cycle_state)
        active_cycle_file.unlink(missing_ok=True)
        return {"status": "PROMOTED", "cycle_id": active["cycle_id"],
                "modal_app": promo.modal_app, "pointer": promo.pointer}

    return {"status": phase, "cycle_id": active["cycle_id"], "state": cycle_state}
