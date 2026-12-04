from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pipelines.sync_mlflow_full_stream import DEFAULT_ARTIFACTS, sync_full_stream

pytestmark = pytest.mark.skipif(
    not importlib.util.find_spec("mlflow"),
    reason="MLflow extra is not installed",
)


def _seed_pre_sync_versions(db_path: Path, artifact_root: Path) -> None:
    """Create a synthetic pre-sync MLflow DB with model versions 1..5."""
    from mlflow import MlflowClient
    from mlflow.entities import Metric

    client = MlflowClient(tracking_uri=f"sqlite:///{db_path}")
    exp_id = client.create_experiment(
        "clinc150-continual-qwen3",
        artifact_location=artifact_root.resolve().as_uri(),
    )
    client.create_registered_model("intent-classifier")

    names = [
        "qwen3-v0-90",
        "qwen3-v1-development-r0",
        "qwen3-v1-development",
        "candidate-20260913T091311-75b24ac1",
        "candidate-20260918T011955-1e8985b1",
    ]
    for idx, name in enumerate(names, start=1):
        run = client.create_run(experiment_id=exp_id, run_name=name)
        client.log_batch(
            run.info.run_id,
            metrics=[
                Metric("macro_f1", 0.96, 0, 0),
                Metric("old_intent_f1", 0.97, 0, 0),
                Metric("new_intent_f1", 0.95, 0, 0),
                Metric("harmonic_f1", 0.96, 0, 0),
                Metric("ood_auroc", 0.96, 0, 0),
                Metric("ood_fpr95", 0.18, 0, 0),
                Metric("forgetting", 0.01, 0, 0),
                Metric("training_time_sec", 800.0, 0, 0),
            ],
        )
        client.set_terminated(run.info.run_id, "FINISHED")
        status = "champion" if idx == 5 else "candidate"
        client.create_model_version(
            name="intent-classifier",
            source=run.info.artifact_uri,
            run_id=run.info.run_id,
            tags={"status": status, "source_model_version": name},
        )
    client.set_registered_model_alias("intent-classifier", "champion", "5")
    client.set_registered_model_alias("intent-classifier", "candidate", "5")
    client.set_registered_model_alias("intent-classifier", "rollback", "1")


def test_sync_full_stream_is_idempotent_and_logs_cycles_and_timeline(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    from intent_mlops.registry.mlflow_backend import MLflowModelRegistry

    if not (DEFAULT_ARTIFACTS / "verified-summary.json").is_file():
        pytest.skip("verified full-stream artifact directory not present")

    db_path = tmp_path / "mlflow.db"
    artifact_root = tmp_path / "mlartifacts"

    first = sync_full_stream(
        db_path=db_path,
        artifacts_dir=DEFAULT_ARTIFACTS,
        artifact_root=artifact_root,
    )
    assert first["cycles_created"] == 5
    assert first["cycles_skipped"] == 0
    assert first["model_versions_created"] == 5
    assert first["timeline_created"] is True

    client = MlflowClient(tracking_uri=f"sqlite:///{db_path}")
    exp_id = first["experiment_id"]
    runs = client.search_runs([exp_id])
    assert len(runs) == 6  # 5 cycle runs + 1 timeline run

    cycle_runs = {
        int(run.data.tags["sequence_trigger"]): run
        for run in runs
        if "sequence_trigger" in run.data.tags
    }
    assert sorted(cycle_runs.keys()) == [3046, 3548, 4295, 4798, 5541]

    for seq, run in cycle_runs.items():
        assert run.data.tags["ingestion_mode"] == "verified_artifact_backfill"
        assert run.data.params["replay_policy"] == "R10"
        assert run.data.params["bootstrap_resamples"] == "2000"
        assert "decision_sha256" in run.data.tags
        assert "protocol_sha256" in run.data.tags
        assert "kaggle_training_ref" in run.data.tags
        assert "kaggle_evaluation_ref" in run.data.tags
        assert "original_run_date" in run.data.tags
        if seq == 3548:
            assert run.data.tags["gate_status"] == "PROMOTED"
            assert run.data.tags["failed_gates"] == "none"
            assert run.data.metrics["gates_passed_count"] == 5.0
        else:
            assert run.data.tags["gate_status"] == "REJECTED"
            assert "G4_ood" in run.data.tags["failed_gates"]
            assert run.data.metrics["gates_passed_count"] == 4.0

    v6_run = cycle_runs[3548]
    assert v6_run.data.params["total_intent_count"] == "117"
    assert v6_run.data.metrics["new_candidate_f1"] == pytest.approx(0.9702068965517242)
    v6_artifacts = {item.path for item in client.list_artifacts(v6_run.info.run_id)}
    assert {
        "decision.json",
        "evaluation_plan.json",
        "serving_manifest.json",
        "label_schema.json",
        "prompt_template.txt",
        "lineage",
    }.issubset(v6_artifacts)

    # Verify MLflowModelRegistry resolves @champion cleanly.
    registry = MLflowModelRegistry(
        tracking_uri=f"sqlite:///{db_path}",
        model_name="intent-classifier",
        experiment_name="clinc150-continual-qwen3",
        artifact_root=artifact_root,
    )
    champion = registry.get_alias("champion")
    assert champion is not None
    assert champion.metadata["source_model_version"] == "candidate-auto-807e6fe469bb45b3"
    assert champion.metrics.new_intent_f1 == pytest.approx(0.9702068965517242)

    # Verify 24-step monitoring timeline run.
    timeline_run = client.get_run(first["timeline_run_id"])
    assert timeline_run.info.run_name == "stream-6000-monitoring-timeline"
    assert timeline_run.data.tags["ingestion_mode"] == "verified_artifact_backfill"
    oos_history = sorted(
        client.get_metric_history(timeline_run.info.run_id, "window_oos_rate"),
        key=lambda m: m.step,
    )
    intents_history = sorted(
        client.get_metric_history(timeline_run.info.run_id, "cumulative_known_intents"),
        key=lambda m: m.step,
    )
    assert len(oos_history) == 24
    assert [m.step for m in oos_history] == list(range(1, 25))
    assert oos_history[0].value == pytest.approx(0.064)
    assert oos_history[-1].value == pytest.approx(0.296)
    assert intents_history[0].value == 90.0
    assert intents_history[10].value == 107.0
    assert intents_history[14].value == 117.0
    assert intents_history[-1].value == 117.0

    # Second run must be 100% idempotent.
    second = sync_full_stream(
        db_path=db_path,
        artifacts_dir=DEFAULT_ARTIFACTS,
        artifact_root=artifact_root,
    )
    assert second["cycles_created"] == 0
    assert second["cycles_skipped"] == 5
    assert second["model_versions_created"] == 0
    assert second["timeline_created"] is False
    assert len(client.search_runs([exp_id])) == 6
    assert len(client.search_model_versions("name='intent-classifier'")) == 5


def test_sync_preserves_v1_to_v5_creates_backup_and_sets_aliases(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    if not (DEFAULT_ARTIFACTS / "verified-summary.json").is_file():
        pytest.skip("verified full-stream artifact directory not present")

    db_path = tmp_path / "mlflow.db"
    artifact_root = tmp_path / "mlartifacts"
    _seed_pre_sync_versions(db_path, artifact_root)

    result = sync_full_stream(
        db_path=db_path,
        artifacts_dir=DEFAULT_ARTIFACTS,
        artifact_root=artifact_root,
    )
    backup_path = tmp_path / "mlflow.db.bak-pre-sync"
    assert result["backup_created"] is True
    assert backup_path.is_file()
    backup_mtime = backup_path.stat().st_mtime_ns

    client = MlflowClient(tracking_uri=f"sqlite:///{db_path}")
    versions = {str(mv.version): mv for mv in client.search_model_versions("name='intent-classifier'")}
    for existing_version in ("1", "2", "3", "4", "5"):
        assert existing_version in versions
    assert len(versions) == 10  # v1..v5 preserved + 5 synced cycles

    champion_mv = client.get_model_version_by_alias("intent-classifier", "champion")
    rollback_mv = client.get_model_version_by_alias("intent-classifier", "rollback")
    assert champion_mv.tags["source_model_version"] == "candidate-auto-807e6fe469bb45b3"
    assert str(rollback_mv.version) == "5"
    assert versions["5"].tags["status"] == "archived"

    # Re-running does not overwrite the backup and creates 0 new records.
    second = sync_full_stream(
        db_path=db_path,
        artifacts_dir=DEFAULT_ARTIFACTS,
        artifact_root=artifact_root,
    )
    assert second["backup_created"] is False
    assert backup_path.stat().st_mtime_ns == backup_mtime
    assert second["cycles_created"] == 0
    assert second["model_versions_created"] == 0


def test_sync_rejects_corrupted_decision_sha256(tmp_path: Path) -> None:
    if not (DEFAULT_ARTIFACTS / "verified-summary.json").is_file():
        pytest.skip("verified full-stream artifact directory not present")

    copied_artifacts = tmp_path / "artifacts"
    shutil.copytree(DEFAULT_ARTIFACTS, copied_artifacts)

    summary = json.loads((copied_artifacts / "verified-summary.json").read_text(encoding="utf-8"))
    corrupted_decision = copied_artifacts / summary["cycles_since_3046"][0]["decision_file"]
    corrupted_decision.write_text(corrupted_decision.read_text(encoding="utf-8") + " ", encoding="utf-8")

    db_path = tmp_path / "mlflow.db"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sync_full_stream(
            db_path=db_path,
            artifacts_dir=copied_artifacts,
            artifact_root=tmp_path / "mlartifacts",
        )
    assert not db_path.exists()


def test_cli_sync_with_custom_db_and_artifacts(tmp_path: Path) -> None:
    if not (DEFAULT_ARTIFACTS / "verified-summary.json").is_file():
        pytest.skip("verified full-stream artifact directory not present")

    db_path = tmp_path / "cli_mlflow.db"
    cmd = [
        sys.executable,
        "-m",
        "pipelines.sync_mlflow_full_stream",
        "--db",
        str(db_path),
        "--artifacts",
        str(DEFAULT_ARTIFACTS),
    ]
    first_proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    first_payload = json.loads(first_proc.stdout)
    assert first_payload["cycles_created"] == 5
    assert first_payload["timeline_created"] is True

    second_proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    second_payload = json.loads(second_proc.stdout)
    assert second_payload["cycles_created"] == 0
    assert second_payload["cycles_skipped"] == 5
    assert second_payload["timeline_created"] is False
