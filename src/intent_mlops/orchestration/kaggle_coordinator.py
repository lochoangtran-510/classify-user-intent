"""Generalized Kaggle Train + Paired Eval + G1-G5 Coordinator (no hardcoded cycle/owner)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.inference.batch import sha256_file
from intent_mlops.orchestration.continual_cycle import advance_cycle
from intent_mlops.training.contracts import ContinualTrainingOutputContract

CoordinatorMode = Literal["dry_run", "mock", "kaggle_live"]
TERMINAL_PHASES = frozenset(
    {"DECISION_READY", "REJECTED", "COMPLETED", "BUDGET_EXHAUSTED", "FAILED", "NEEDS_ATTENTION"}
)


def default_kaggle_cli(args: list[str]) -> str:
    command = [shutil.which("kaggle") or "kaggle", "kernels", *args]
    result = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    if result.returncode:
        raise RuntimeError("Kaggle command failed; check authentication, quota and job logs")
    return result.stdout


def parse_kaggle_status(output: str) -> str:
    text = output.upper()
    for label in ("COMPLETE", "RUNNING", "QUEUED", "ERROR", "CANCELLED"):
        if label in text:
            return label
    return "UNAVAILABLE"


@dataclass(frozen=True)
class KaggleCycleConfig:
    cycle_id: str
    kaggle_owner: str
    snapshot_dir: Path
    parent_bundle: Path
    parent_kernel: str
    detector_bundle: Path
    detector_kernel: str
    mode: CoordinatorMode = "dry_run"
    max_training_jobs: int = 1
    protocol_lock: Path | None = None
    promotion_policy: Path | None = None
    mock_accept: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"dry_run", "mock", "kaggle_live"}:
            raise ValueError(f"Unsupported coordinator mode: {self.mode}")
        if self.max_training_jobs < 1:
            raise ValueError("max_training_jobs must be positive")
        if not self.kaggle_owner.strip() or "/" in self.kaggle_owner:
            raise ValueError("kaggle_owner must be a non-empty username without '/'")


class KaggleCycleCoordinator:
    """Single-tick, crash-safe coordinator for Kaggle QLoRA Train -> Paired Eval -> G1-G5."""

    def __init__(
        self,
        work_dir: str | Path,
        config: KaggleCycleConfig,
        *,
        repository: SQLiteRepository | None = None,
        kaggle_cli: Callable[[list[str]], str] = default_kaggle_cli,
    ):
        self.work_dir = Path(work_dir)
        self.config = config
        self.repository = repository
        self.kaggle_cli = kaggle_cli
        self.state_path = self.work_dir / "cycle-state.json"

    def _load_or_init_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        manifest_path = self.config.snapshot_dir / "promotion_data_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        slug_suffix = self.config.cycle_id.lower().replace("_", "-")
        state = {
            "cycle_id": self.config.cycle_id,
            "mode": self.config.mode,
            "phase": "SNAPSHOT_READY",
            "kaggle_owner": self.config.kaggle_owner,
            "training_ref": f"{self.config.kaggle_owner}/qwen3-train-{slug_suffix}",
            "evaluation_ref": f"{self.config.kaggle_owner}/qwen3-eval-{slug_suffix}",
            "snapshot": str(self.config.snapshot_dir),
            "parent_bundle": str(self.config.parent_bundle),
            "parent_kernel": self.config.parent_kernel,
            "detector_bundle": str(self.config.detector_bundle),
            "detector_kernel": self.config.detector_kernel,
            "candidate_version": manifest.get("candidate_version", f"candidate-{slug_suffix}"),
            "dataset_version": manifest.get("data_version", f"data-{slug_suffix}"),
            "schema_version": manifest.get("schema_version", f"schema-{slug_suffix}"),
            "champion_version": manifest.get("champion_version", "unknown"),
            "training_jobs_submitted": 0,
            "max_training_jobs": self.config.max_training_jobs,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        self._save_state(state)
        return state

    def _save_state(self, state: dict[str, Any]) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = datetime.now(UTC).isoformat()
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)
        self._sync_retrain_job(state)

    def _sync_retrain_job(self, state: dict[str, Any]) -> None:
        if self.repository is None:
            return
        job_id = str(state["cycle_id"])
        now = state["updated_at"]
        if self.repository.get_retrain_job(job_id) is None:
            self.repository.create_retrain_job(
                {
                    "job_id": job_id,
                    "trigger_reason": "LIVE_RETRAIN_POLICY",
                    "dataset_version": state.get("dataset_version", "unknown"),
                    "schema_version": state.get("schema_version", "unknown"),
                    "model_parent": state.get("champion_version", "unknown"),
                    "strategy": f"kaggle_qlora:{state.get('mode', 'dry_run')}",
                    "status": state["phase"],
                    "created_at": now,
                    "updated_at": now,
                    "external_job_id": state.get("training_ref"),
                    "error_message": state.get("reason"),
                }
            )
        else:
            self.repository.update_retrain_job(job_id, state["phase"], now, error=state.get("reason"))

    def _remote_status(self, ref: str) -> str:
        try:
            return parse_kaggle_status(self.kaggle_cli(["status", ref]))
        except RuntimeError:
            return "UNAVAILABLE"

    def _submit_training_live(self, state: dict[str, Any]) -> dict[str, Any]:
        from pipelines.run_kaggle_qwen3_continual import prepare_job as prepare_train_job

        prepared_dir = self.work_dir / "prepared-training"
        slug = state["training_ref"].split("/", 1)[1]
        prepare_train_job(
            owner=state["kaggle_owner"],
            slug=slug,
            snapshot=Path(state["snapshot"]),
            parent_bundle=Path(state["parent_bundle"]),
            parent_kernel=state["parent_kernel"],
            destination=prepared_dir,
            promotion_policy=self.config.promotion_policy,
        )
        # Durable submission intent BEFORE pushing to Kaggle prevents duplicate submissions on retry.
        state["prepared_training_dir"] = str(prepared_dir)
        state["training_jobs_submitted"] = int(state.get("training_jobs_submitted", 0)) + 1
        state["phase"] = "TRAIN_SUBMITTING"
        self._save_state(state)
        self.kaggle_cli(["push", "-p", str(prepared_dir), "--accelerator", "NvidiaTeslaT4"])
        state["phase"] = "TRAINING"
        self._save_state(state)
        return state

    def _prepare_evaluation_live(self, state: dict[str, Any]) -> dict[str, Any]:
        from pipelines.run_kaggle_continual_eval import prepare_job as prepare_eval_job

        work = self.work_dir / "attempts" / uuid4().hex
        training_dir = work / "training"
        training_dir.mkdir(parents=True)
        self.kaggle_cli(["output", state["training_ref"], "-p", str(training_dir)])
        candidate = training_dir / "qwen3_continual_bundle"
        if not candidate.exists():
            candidate = training_dir
        _, manifest = ContinualTrainingOutputContract().validate(candidate)
        expected = json.loads((Path(state["snapshot"]) / "promotion_data_manifest.json").read_text(encoding="utf-8"))
        if manifest["model_version"] != expected["candidate_version"]:
            raise ValueError("Downloaded training output has a different candidate identity")
        prepared = prepare_eval_job(
            destination=work / "prepared-evaluation",
            snapshot=Path(state["snapshot"]),
            candidate=candidate,
            owner=state["kaggle_owner"],
            candidate_kernel=state["training_ref"],
            slug=state["evaluation_ref"].split("/", 1)[1],
            protocol_lock=self.config.protocol_lock,
            parent_bundle=Path(state["parent_bundle"]),
            parent_kernel=state["parent_kernel"],
            detector_bundle=Path(state["detector_bundle"]),
            detector_kernel=state["detector_kernel"],
        )
        return {
            "prepared": str(prepared.relative_to(self.work_dir)),
            "candidate": str(candidate.relative_to(self.work_dir)),
            "plan_sha256": sha256_file(prepared / "evaluation_plan.json"),
            "script_sha256": sha256_file(prepared / "paired_evaluation.py"),
        }

    def _submit_evaluation_live(self, state: dict[str, Any]) -> None:
        artifacts = state["evaluation_artifacts"]
        prepared = self.work_dir / artifacts["prepared"]
        if (
            sha256_file(prepared / "evaluation_plan.json") != artifacts["plan_sha256"]
            or sha256_file(prepared / "paired_evaluation.py") != artifacts["script_sha256"]
        ):
            raise ValueError("Prepared evaluation changed before submission")
        self.kaggle_cli(["push", "-p", str(prepared), "--accelerator", "NvidiaTeslaT4"])

    def _finish_evaluation_live(self, state: dict[str, Any]) -> dict[str, Any]:
        work = self.work_dir / "decisions" / uuid4().hex
        evaluation_dir = work / "evaluation"
        evaluation_dir.mkdir(parents=True)
        self.kaggle_cli(["output", state["evaluation_ref"], "-p", str(evaluation_dir)])
        prepared = self.work_dir / state["evaluation_artifacts"]["prepared"]
        output_dir = work / "promotion"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pipelines.evaluate_continual_candidate",
                "--evaluation",
                str(evaluation_dir),
                "--prepared",
                str(prepared),
                "--output",
                str(output_dir),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if result.returncode:
            raise RuntimeError("Paired evidence validation failed; preserve outputs for inspection")
        decision = json.loads((output_dir / "decision.json").read_text(encoding="utf-8"))
        return {
            "accepted": bool(decision["accepted"]),
            "path": str(output_dir.relative_to(self.work_dir)),
            "sha256": sha256_file(output_dir / "decision.json"),
            "failed_gates": decision.get("failed_gates", []),
        }

    def _tick_mock(self, state: dict[str, Any]) -> dict[str, Any]:
        phase = state["phase"]
        if phase == "SNAPSHOT_READY":
            state["training_jobs_submitted"] = int(state.get("training_jobs_submitted", 0)) + 1
            state["phase"] = "TRAINING"
        elif phase == "TRAINING":
            state["phase"] = "EVALUATING"
        elif phase == "EVALUATING":
            decision_dir = self.work_dir / "decisions" / "mock"
            decision_dir.mkdir(parents=True, exist_ok=True)
            decision_path = decision_dir / "decision.json"
            payload = {
                "accepted": self.config.mock_accept,
                "candidate_version": state["candidate_version"],
                "failed_gates": [] if self.config.mock_accept else ["G4_ood_auroc"],
                "mode": "mock",
            }
            decision_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            state["decision"] = {
                "accepted": self.config.mock_accept,
                "path": str(decision_dir.relative_to(self.work_dir)),
                "sha256": sha256_file(decision_path),
                "failed_gates": payload["failed_gates"],
            }
            state["phase"] = "DECISION_READY" if self.config.mock_accept else "REJECTED"
            if not self.config.mock_accept:
                state["reason"] = "QUALITY_GATE_REJECTED"
        self._save_state(state)
        return state

    def tick(self) -> dict[str, Any]:
        """Advance the cycle by at most one non-blocking state-machine step."""
        state = self._load_or_init_state()
        phase = state["phase"]
        if phase in TERMINAL_PHASES:
            return state
        if phase == "SNAPSHOT_READY":
            if int(state.get("training_jobs_submitted", 0)) >= int(state.get("max_training_jobs", 1)):
                state.update(phase="BUDGET_EXHAUSTED", reason="MAX_TRAINING_JOBS_REACHED")
                self._save_state(state)
                return state
            if self.config.mode == "dry_run":
                state["dry_run_planned_push"] = state["training_ref"]
                self._save_state(state)
                return state
            if self.config.mode == "mock":
                return self._tick_mock(state)
            return self._submit_training_live(state)

        if self.config.mode == "mock":
            return self._tick_mock(state)
        if self.config.mode == "dry_run":
            return state

        state = advance_cycle(
            state,
            status=self._remote_status,
            prepare_evaluation=self._prepare_evaluation_live,
            submit_evaluation=self._submit_evaluation_live,
            finish=self._finish_evaluation_live,
            save=self._save_state,
        )
        if state["phase"] == "DECISION_READY" and not state.get("decision", {}).get("accepted", False):
            state.update(phase="REJECTED", reason="QUALITY_GATE_REJECTED")
            self._save_state(state)
        return state

