"""Summarize completed review experiments without rerunning inference or replay."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.simulation.batch_replay import write_json


def summarize(directory):
    report = json.loads((directory / "comparison.json").read_text())
    oracle_path = PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1/oracle.jsonl"
    if sha256_file(oracle_path) != report["oracle_sha256"]:
        raise ValueError("Oracle provenance mismatch")
    oracle = {r["event_id"]: r for r in read_jsonl(oracle_path)}
    groups = defaultdict(list)
    for row in report["results"]:
        groups[row["budget"], row["method"]].append(row)
        run = directory / f"{row['method']}-b{row['budget']}-s{row['seed']}"
        selections = read_jsonl(run / "review-selection.jsonl")
        selected = {s["candidate"]["sample_id"] for w in selections for s in w["selected"]}
        reviews = read_jsonl(run / "resolved-reviews.jsonl")
        if len(reviews) != len({r["sample_id"] for r in reviews}):
            raise ValueError("Duplicate resolved reviews")
        if any(r["sample_id"] not in selected for r in reviews):
            raise ValueError("Review outside selected population")
        for window in selections:
            for item in window["selected"]:
                if (
                    oracle[item["candidate"]["sample_id"]]["arrival_sequence"]
                    > window["selected_at_sequence"]
                ):
                    raise ValueError("Selected an unarrived sample")
        for review in reviews:
            truth = oracle[review["sample_id"]]
            if review["released_at_sequence"] < truth["label_release_sequence"]:
                raise ValueError("Oracle label released early")
            if review["resolved_label"] != truth["true_intent"]:
                raise ValueError("Resolved label differs from oracle")
    aggregated = []
    for (budget, method), rows in sorted(groups.items()):
        triggers = [r for r in rows if r["first_retrain_at"] is not None]
        aggregated.append(
            {
                "budget": budget,
                "method": method,
                "runs": len(rows),
                "reviews_resolved": rows[0]["reviews_resolved"],
                "new_intents_mean": mean(r["new_intents_discovered"] for r in rows),
                "new_intents_range": [
                    min(r["new_intents_discovered"] for r in rows),
                    max(r["new_intents_discovered"] for r in rows),
                ],
                "ready_intents_mean": mean(r["ready_intents"] for r in rows),
                "new_samples_mean": mean(r["confirmed_new_samples"] for r in rows),
                "triggered_runs": len(triggers),
                "first_retrain_mean": mean(r["first_retrain_at"] for r in triggers)
                if triggers
                else None,
                "reviews_at_trigger_mean": mean(r["reviews_at_first_retrain"] for r in triggers)
                if triggers
                else None,
                "snapshot_intents_mean": mean(r["snapshot_new_intents"] for r in triggers)
                if triggers
                else None,
                "elapsed_seconds_mean": mean(r["elapsed_seconds"] for r in rows),
            }
        )
    write_json(directory / "aggregate.json", aggregated)
    return report, aggregated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--log-mlflow", action="store_true")
    args = parser.parse_args()
    report, aggregated = summarize(args.directory)
    if args.log_mlflow:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'runtime/mlflow.db'}")
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("clinc150-continual-qwen3")
        if experiment is None:
            raise ValueError("Initialize the project's MLflow experiment first")
        digest = canonical_sha256(report)
        existing = client.search_runs(
            [experiment.experiment_id], filter_string=f"tags.review_comparison_sha256 = '{digest}'"
        )
        finished = [r for r in existing if r.info.status == "FINISHED"]
        if finished:
            run_id = finished[0].info.run_id
        else:
            with mlflow.start_run(
                experiment_id=experiment.experiment_id,
                run_name=args.directory.name,
                tags={
                    "component": "review_comparison",
                    "evaluation_mode": "development",
                    "review_comparison_sha256": digest,
                    "prediction_source": "frozen_gpu_batch",
                },
            ) as run:
                mlflow.log_params(
                    {
                        "arrivals": report["config"]["limit"],
                        "seeds": str(report["config"]["seeds"]),
                        "audit_fraction": report["config"]["audit_fraction"],
                        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
                        "training_jobs": 0,
                        "label_propagation": False,
                    }
                )
                for row in aggregated:
                    prefix = f"{row['method']}_b{row['budget']}"
                    mlflow.log_metrics(
                        {
                            f"{prefix}_{key}": float(value)
                            for key, value in row.items()
                            if isinstance(value, (int, float)) and key != "budget"
                        }
                    )
                for name in ("comparison.json", "aggregate.json", "report.md"):
                    mlflow.log_artifact(
                        str(args.directory / name), artifact_path="review_comparison"
                    )
                run_id = run.info.run_id
        write_json(args.directory / "mlflow.json", {"run_id": run_id})
        print(f"MLflow run: {run_id}")
    print(json.dumps(aggregated, indent=2))


if __name__ == "__main__":
    main()
