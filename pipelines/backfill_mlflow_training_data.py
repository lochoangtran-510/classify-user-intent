"""Backfill added training datasets & MLflow Dataset Inputs for all Registered Model Versions.

For each model version (v1..v10) in MLflow:
  1. Resolves the exact newly added (or baseline Stage-0 for v1) training utterances.
  2. Logs `training_data/added_training_data.csv`, `added_training_data.jsonl`, and
     `added_data_summary.json` directly into that version's MLflow run artifacts.
  3. Logs a native MLflow Dataset Input (`mlflow.data.from_pandas`) so the MLflow UI
     "Datasets" column & Run Overview clearly display the added training dataset.
  4. Attaches `added_intents`, `added_intent_count`, `added_sample_count`,
     `added_dataset_name`, and `training_data_artifact` tags onto both Run & Model Version.

Idempotent: safe to run repeatedly against `runtime/mlflow.db` and `runtime/mlflow.db.clean-v10`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from intent_mlops.social_care.training_data_lineage import (
    DEFAULT_CLINC_DIR,
    DEFAULT_FULL_STREAM_DIR,
    load_historical_training_rows,
    log_added_training_data_to_mlflow,
    read_training_data_from_mlflow_run,
)

DEFAULT_MODEL_NAME = "intent-classifier"


def backfill_mlflow_db(
    *,
    db_path: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    artifacts_dir: Path = DEFAULT_FULL_STREAM_DIR,
    clinc_dir: Path = DEFAULT_CLINC_DIR,
) -> list[dict[str, Any]]:
    tracking_uri = f"sqlite:///{db_path.resolve()}"
    client = MlflowClient(tracking_uri=tracking_uri)
    versions = sorted(
        client.search_model_versions(f"name='{model_name}'"),
        key=lambda mv: int(mv.version),
    )

    results: list[dict[str, Any]] = []
    for mv in versions:
        ver = str(mv.version)
        run_id = str(mv.run_id or "")
        tags = dict(mv.tags or {})
        source_model_version = str(tags.get("source_model_version") or f"v{ver}")
        if not run_id:
            results.append({"version": ver, "skipped": True, "reason": "no_run_id"})
            continue

        run = client.get_run(run_id)
        artifact_uri = str(run.info.artifact_uri or "")
        rows, meta = load_historical_training_rows(
            source_model_version,
            artifacts_dir=artifacts_dir,
            clinc_dir=clinc_dir,
        )
        if not rows:
            rows, meta = read_training_data_from_mlflow_run(
                client, run_id=run_id, artifact_uri=artifact_uri
            )

        if not rows:
            results.append(
                {
                    "version": ver,
                    "source_model_version": source_model_version,
                    "skipped": True,
                    "reason": "no_training_rows_found",
                }
            )
            continue

        seq_tag = tags.get("sequence_trigger") or run.data.tags.get("sequence_trigger")
        context = str(
            meta.get("context")
            or ("baseline_stage0" if source_model_version == "qwen3-v0-90" else "training_added")
        )
        if context == "baseline_stage0":
            dataset_name = f"stage0_baseline_v{ver}_90_intents"
        elif seq_tag:
            dataset_name = f"added_train_v{ver}_seq{seq_tag}"
        else:
            dataset_name = f"added_train_v{ver}_{source_model_version[:24]}"

        replay_cnt = int(
            meta.get("replay_sample_count")
            or run.data.params.get("replay_sample_count")
            or 0
        )
        total_intents = int(run.data.params.get("total_intent_count") or 0)
        snap_sha = str(
            meta.get("snapshot_sha256")
            or tags.get("snapshot_sha256")
            or run.data.tags.get("snapshot_sha256")
            or ""
        )

        lineage_tags = log_added_training_data_to_mlflow(
            client,
            run_id,
            dataset_name=dataset_name,
            model_version_name=source_model_version,
            rows=rows,
            new_intents=list(meta.get("new_intents") or []),
            replay_sample_count=replay_cnt,
            total_intent_count=total_intents,
            snapshot_sha256=snap_sha,
            context=context,
            note=str(meta.get("note") or ""),
        )
        for k, v in lineage_tags.items():
            try:
                client.set_model_version_tag(model_name, ver, k, v)
            except MlflowException:
                pass

        results.append(
            {
                "version": ver,
                "run_id": run_id,
                "source_model_version": source_model_version,
                "dataset_name": dataset_name,
                "context": context,
                "added_sample_count": len(rows),
                "added_intent_count": len(meta.get("new_intents") or []),
            }
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Backfill added training data CSV/JSONL & MLflow Dataset Inputs for all model versions."
    )
    parser.add_argument(
        "--db",
        type=Path,
        action="append",
        dest="dbs",
        help="Path to MLflow SQLite DB (repeatable). Defaults to runtime/mlflow.db and runtime/mlflow.db.clean-v10.",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    args = parser.parse_args()

    targets = args.dbs or [
        p
        for p in (
            PROJECT_ROOT / "runtime" / "mlflow.db",
            PROJECT_ROOT / "runtime" / "mlflow.db.clean-v10",
        )
        if p.is_file()
    ]
    report: dict[str, Any] = {}
    for db_path in targets:
        report[str(db_path)] = backfill_mlflow_db(db_path=db_path, model_name=args.model_name)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
