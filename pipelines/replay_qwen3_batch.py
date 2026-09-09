"""Replay real predictions, resolve delayed reviews, and prepare the first V1 snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from intent_mlops.config import load_settings
from intent_mlops.inference.batch import read_jsonl
from intent_mlops.registry.factory import build_model_registry
from intent_mlops.registry.mlflow_backend import MLflowModelRegistry
from intent_mlops.simulation.batch_replay import replay_batch, write_json
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot
from pipelines.run_kaggle_qwen3_stream import DEFAULT_STREAM, PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path,
                        default=PROJECT_ROOT / "runtime/kaggle/qwen3-stream/qwen3_stream_bundle")
    parser.add_argument("--stream", type=Path, default=DEFAULT_STREAM)
    parser.add_argument("--oracle", type=Path, default=DEFAULT_STREAM.with_name("oracle.jsonl"))
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "runtime/experiments/stream-v1-development")
    parser.add_argument("--settings", type=Path, default=PROJECT_ROOT / "configs/stream_development.yaml")
    parser.add_argument("--mlflow-config", type=Path, default=PROJECT_ROOT / "configs/mlflow.yaml")
    parser.add_argument("--skip-mlflow", action="store_true")
    parser.add_argument("--candidate-version", default="qwen3-v1-development")
    args = parser.parse_args()
    settings = yaml.safe_load(args.settings.read_text())
    draft = yaml.safe_load((PROJECT_ROOT / "configs/retrain_policy_stage1.yaml").read_text())
    training = yaml.safe_load((PROJECT_ROOT / "configs/training_policy_stage1.yaml").read_text())
    summary = replay_batch(bundle=args.bundle, stream=args.stream, oracle=args.oracle,
                           output=args.output, draft=draft, settings=settings, training_policy=training)
    if summary["first_retrain_request"]:
        decision = summary["first_retrain_request"]["decision"]
        selected = settings["selected"]
        build_continual_training_snapshot(
            output_dir=args.output / "snapshot",
            champion_schema=json.loads((args.bundle / "label_schema.json").read_text()),
            parent_model={"model_version": decision["champion_version"]},
            confirmed_new_rows=read_jsonl(args.output / "confirmed-new.jsonl"),
            old_training_rows=read_jsonl(DEFAULT_STREAM.with_name("initial_train_stage0.jsonl")),
            validation_pool=read_jsonl(DEFAULT_STREAM.with_name("validation_pool.jsonl")),
            training_policy=training,
            config=SnapshotConfig(
                candidate_version=args.candidate_version,
                data_version=decision["output"]["dataset_version_to_build"],
                schema_version=f"{args.candidate_version}-schema",
                min_train_samples_per_new_intent=selected["min_train_samples_per_new_intent"],
                min_total_new_train_samples=selected["min_total_new_train_samples"],
                replay_per_old_intent=settings["replay_per_old_intent"],
            ),
        )
        summary["snapshot"] = str(args.output / "snapshot")
        write_json(args.output / "summary.json", summary)
    if not args.skip_mlflow:
        registry = build_model_registry(load_settings(args.mlflow_config))
        if not isinstance(registry, MLflowModelRegistry):
            raise ValueError("--mlflow-config must select MLflow")
        run_id = registry.log_stream_replay(args.output)
        write_json(args.output / "mlflow_run.json", {"run_id": run_id})
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
