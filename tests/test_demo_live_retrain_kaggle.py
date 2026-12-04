from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from apps.social_care.main import create_app
from intent_mlops.inference.batch import read_jsonl
from intent_mlops.social_care.engine import SocialCareEngine
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot
from pipelines.demo_live_retrain_kaggle import (
    TEST_POOL_PATH,
    V6_LABEL_SCHEMA,
    VALIDATION_POOL_PATH,
    KaggleJobTracker,
    build_v6_replay_pool,
    evaluate_validation_fast_gates,
    parse_kaggle_progress_line,
    run_e2e_retrain_pipeline,
)
from pipelines.run_kaggle_qwen3_continual import prepare_job

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_parse_kaggle_progress_line_and_eta_tracker() -> None:
    line_gpu = '[PROGRESS] {"devices": ["Tesla T4", "Tesla T4"], "gpus": 2, "pct": 10.0, "phase": "gpu_check"}'
    parsed = parse_kaggle_progress_line(line_gpu)
    assert parsed is not None
    assert parsed["phase"] == "gpu_check"
    assert parsed["gpus"] == 2

    line_step = (
        '[PROGRESS] {"elapsed_s": 180.0, "epoch": 1.0, "eta_s": 360.0, "loss": 0.2145, '
        '"max_steps": 111, "pct": 42.0, "phase": "train_step", "step": 37, "total_epochs": 3.0, "world_size": 2}'
    )
    tracker = KaggleJobTracker(
        job_kind="train",
        kernel_ref="trnhongxunlc/qwen3-demo-test",
        expected_total_sec=960.0,
        total_epochs=3.0,
    )
    tracker.update_status("KernelWorkerStatus.RUNNING")
    assert tracker.ingest_line(line_gpu) is True
    assert tracker.ingest_line(line_step) is True
    snap = tracker.snapshot()
    assert snap["gpu_count"] == 2
    assert snap["world_size"] == 2
    assert snap["gpu_name"] == "Tesla T4"
    assert snap["step"] == 37
    assert snap["max_steps"] == 111
    assert snap["percent"] >= 42.0
    assert snap["eta_sec"] is not None and snap["eta_sec"] > 0

    # Fallback HuggingFace log line parsing
    fallback = parse_kaggle_progress_line("{'loss': 0.1832, 'grad_norm': 0.4, 'epoch': 1.5}")
    assert fallback is not None
    assert fallback["phase"] == "train_step"
    assert fallback["loss"] == pytest.approx(0.1832)

    tracker.update_status("KernelWorkerStatus.COMPLETE")
    done = tracker.snapshot()
    assert done["percent"] == 100.0
    assert done["eta_sec"] == 0.0


def test_prepare_job_enforces_2gpu_and_accelerate_ddp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema = {
        "schema_version": "schema-v0",
        "oos_label": "oos",
        "intents": [{"id": 0, "name": "old-a"}, {"id": 1, "name": "old-b"}],
    }
    parent = tmp_path / "parent"
    (parent / "adapter").mkdir(parents=True)
    (parent / "adapter/adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")
    (parent / "adapter/adapter_model.safetensors").write_bytes(b"adapter-bytes")
    (parent / "label_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (parent / "predictions.parquet").write_bytes(b"preds")
    (parent / "metrics.json").write_text(
        json.dumps(
            {
                "macro_f1": 0.9,
                "old_intent_f1": 0.9,
                "new_intent_f1": 0.9,
                "harmonic_f1": 0.9,
                "forgetting": 0.0,
                "training_time_sec": 10.0,
            }
        ),
        encoding="utf-8",
    )
    (parent / "training_manifest.json").write_text(
        json.dumps(
            {
                "base_model": "Qwen/Qwen3-4B-Instruct-2507",
                "base_model_resolved_revision": "main",
                "parent_model": "qwen3-v0-90",
                "model_version": "champion-v6",
                "data_version": "data-v6",
                "schema_version": "schema-v0",
                "strategy": "QLORA_CONTINUAL",
                "replay_version": "r10",
                "serving_mode": "generative_label",
                "initialized_from_champion_adapter": True,
                "promotion_evaluation_performed": False,
                "ood_metrics_status": "pending_frozen_promotion_evaluation",
                "training_policy_sha256": "policy-sha",
            }
        ),
        encoding="utf-8",
    )
    policy = yaml.safe_load((PROJECT_ROOT / "configs/training_policy_stage1.yaml").read_text())
    snapshot = tmp_path / "snapshot"
    build_continual_training_snapshot(
        output_dir=snapshot,
        champion_schema=schema,
        parent_model={
            "model_version": "champion-v6",
            "adapter_model_sha256": hashlib.sha256(b"adapter-bytes").hexdigest(),
        },
        confirmed_new_rows=[{"sample_id": f"new-{i}", "text": f"hotel {i}", "label": "new-a"} for i in range(5)],
        old_training_rows=[
            {"sample_id": f"old-{lbl}-{i}", "text": f"old {lbl} {i}", "label": lbl}
            for lbl in ("old-a", "old-b")
            for i in range(5)
        ],
        validation_pool=[
            {"sample_id": f"val-{lbl}-{i}", "text": f"val {lbl} {i}", "label": lbl}
            for lbl in ("old-a", "old-b", "new-a")
            for i in range(10)
        ],
        training_policy=policy,
        config=SnapshotConfig("cand-2gpu", "data-1", "schema-1", 5, 5, 0),
    )

    job_dir = prepare_job(
        owner="trnhongxunlc",
        slug="test-2gpu",
        snapshot=snapshot,
        parent_bundle=parent,
        parent_kernel="trnhongxunlc/qwen3-auto-807e6fe469bb45b3",
        destination=tmp_path / "prepared",
        require_multi_gpu=True,
        logging_steps=5,
        epochs_override=2,
    )
    metadata = json.loads((job_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    resolved = json.loads((job_dir / "resolved_config.json").read_text(encoding="utf-8"))
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["enable_gpu"] == "true"
    assert resolved["training"]["require_multi_gpu"] is True
    assert resolved["training"]["logging_steps"] == 5
    assert resolved["training"]["epochs"] == 2

    spec = importlib.util.spec_from_file_location("rendered_2gpu", job_dir / "qwen3_continual.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1) When only 1 GPU is visible, require_multi_gpu=True MUST fail loudly
    fake_torch_1gpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda _idx: "Tesla P100",
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_1gpu)
    with pytest.raises(RuntimeError, match="Multi-GPU"):
        mod._launch_workers()

    # 2) When 2 T4 GPUs are visible, MUST invoke accelerate launch --multi_gpu --num_processes 2
    launched: list[list[str]] = []
    fake_torch_2gpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda _idx: "Tesla T4",
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_2gpu)
    monkeypatch.setattr(mod.subprocess, "check_call", lambda cmd, env=None: launched.append(cmd))
    mod._launch_workers()
    assert len(launched) == 1
    assert launched[0][:5] == ["accelerate", "launch", "--multi_gpu", "--num_processes", "2"]


def test_build_v6_replay_pool_covers_117_intents_with_zero_leakage(tmp_path: Path) -> None:
    pool_path = build_v6_replay_pool(output_path=tmp_path / "v6_replay_pool.jsonl")
    rows = read_jsonl(pool_path)
    v6_schema = json.loads(V6_LABEL_SCHEMA.read_text(encoding="utf-8"))
    v6_intents = {str(item["name"]) for item in v6_schema["intents"]}
    present_labels = {str(row["label"]) for row in rows}
    assert v6_intents <= present_labels

    # Verify the newly added V6 rows have 0 overlap with held-out validation/test pools
    added_rows = [row for row in rows if str(row.get("sample_id", "")).startswith("clinc_v6_replay_")]
    assert len(added_rows) >= 100  # 10 V6 intents * >=10 rows each
    heldout = {
        str(row["text"]).strip().casefold()
        for path in (VALIDATION_POOL_PATH, TEST_POOL_PATH)
        for row in read_jsonl(path)
    }
    assert not any(str(row["text"]).strip().casefold() in heldout for row in added_rows)


def test_validation_fast_gates_block_single_gpu_when_2gpu_required(tmp_path: Path) -> None:
    snap = tmp_path / "snap"
    bundle = tmp_path / "bundle"
    snap.mkdir()
    bundle.mkdir()
    (snap / "promotion_data_manifest.json").write_text(
        json.dumps({"schema_valid": True, "duplicate_count": 0, "leakage_count": 0, "training_validation_overlap_count": 0}),
        encoding="utf-8",
    )
    (snap / "train.jsonl").write_text(
        json.dumps({"sample_id": "s1", "text": "Book a hotel room in Da Nang", "label": "book_hotel"}) + "\n",
        encoding="utf-8",
    )
    (bundle / "training_manifest.json").write_text(
        json.dumps(
            {
                "initialized_from_champion_adapter": True,
                "peak_reserved_vram_gb_max_per_gpu": 6.4,
                "world_size": 1,
            }
        ),
        encoding="utf-8",
    )
    (bundle / "metrics.json").write_text(
        json.dumps(
            {
                "macro_f1": 0.975,
                "old_intent_f1": 0.974,
                "new_intent_f1": 0.98,
                "harmonic_f1": 0.977,
                "forgetting": 0.0,
                "training_time_sec": 600.0,
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame([{"sample_id": "v1", "true_label": "book_hotel", "predicted_label": "book_hotel"}]).to_parquet(
        bundle / "predictions.parquet", index=False
    )
    accepted, gates, _ = evaluate_validation_fast_gates(
        snapshot_dir=snap, bundle_dir=bundle, require_2gpu=True
    )
    assert accepted is False
    assert gates["G5_serving"]["accepted"] is False
    assert "G5_serving:multi_gpu_ddp_verified" in gates["G5_serving"]["reasons"]


def test_e2e_mock_pipeline_trigger_to_autopromote_over_rbac_api(tmp_path: Path) -> None:
    mlflow_db = tmp_path / "mlflow.db"
    engine = SocialCareEngine(
        db_path=tmp_path / "demo.db",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
        mlflow_artifact_root=tmp_path / "mlartifacts",
        enable_modal_remote=False,
        enable_online_translation=False,
        prefer_fastembed=False,
    )
    app = create_app(engine=engine, auto_seed_if_empty=False, enforce_rbac=True)
    with TestClient(app) as test_client:
        summary = run_e2e_retrain_pipeline(
            mode="mock",
            eval_mode="validation_fast",
            http_client=test_client,
            cache_dir=tmp_path / "cache",
            work_dir=tmp_path / "runs",
            reset_first=True,
            require_2gpu=True,
        )
        assert summary["trigger_ready"] is True
        assert summary["world_size"] == 2
        assert summary["accepted"] is True
        assert summary["gate_status"] == "PROMOTED"
        assert summary["before_query"]["action_type"] == "OOD_BLOCK"
        assert summary["after_query"]["action_type"] == "AUTO_REPLY"
        assert summary["after_query"]["predicted_intent"] == "book_hotel"
        assert summary["serving_before"]["intent_count"] == 117
        assert summary["serving_after"]["intent_count"] == 120
        assert summary["mlflow_after"]["champion_version"] == summary["record_result"]["mlflow_model_version"]

        # Verify Web UI endpoints reflect the completed 2x T4 Kaggle cycle & progress
        prog = test_client.get("/api/mlops/retrain-progress").json()
        assert prog["status"] == "completed"
        assert prog["percent"] == 100.0
        assert prog["world_size"] == 2
        assert prog["gate_status"] == "PROMOTED"

        hist = test_client.get("/api/mlops/history-6000").json()
        live_cycles = hist["live_cycles"]
        assert any(
            c["candidate_version"] == summary["candidate_version"] and c["accepted"] == 1
            for c in live_cycles
        )
