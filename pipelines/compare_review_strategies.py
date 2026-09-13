"""Paired Stage-1 review ablation; frozen predictions, delayed oracle, no training."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import public_stream, read_jsonl, sha256_file
from intent_mlops.retraining.cluster_review import ClusterReviewSelector
from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.simulation.batch_replay import replay_batch, write_json
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=ROOT / "runtime/review-embeddings")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty experiment output directory")
    config = yaml.safe_load((ROOT / "configs/review_comparison.yaml").read_text())
    assert config["cluster"] == {
        "pool_budget_multiplier": 3,
        "representatives_per_cluster_target": 3,
        "n_init": 10,
    }
    assert config["limit"] == 2000 and config["methods"] == ["ood", "cluster"]
    data = ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
    bundle = ROOT / "runtime/kaggle/qwen3-stream/qwen3_stream_bundle"
    em = json.loads((args.embeddings / "manifest.json").read_text())
    assert em["public_prefix_sha256"] == canonical_sha256(
        public_stream(data / "stream.jsonl", 2000)
    )
    assert not em["oracle_accessed"] and not em["fit_on_stream"]
    for name, value in em["artifact_sha256"].items():
        assert name in {"embeddings.npy", "event_ids.json"}
        assert sha256_file(args.embeddings / name) == value
    ids = json.loads((args.embeddings / "event_ids.json").read_text())
    vectors = np.load(args.embeddings / "embeddings.npy", allow_pickle=False)
    assert ids == [r["event_id"] for r in public_stream(data / "stream.jsonl", 2000)]
    assert vectors.shape == (2000, em["dimension"]) and np.isfinite(vectors).all()
    embeddings = dict(zip(ids, vectors, strict=True))
    draft = yaml.safe_load((ROOT / "configs/retrain_policy_stage1.yaml").read_text())
    settings = yaml.safe_load((ROOT / "configs/stream_development.yaml").read_text())
    training = yaml.safe_load((ROOT / "configs/training_policy_stage1.yaml").read_text())
    schema = json.loads((bundle / "label_schema.json").read_text())
    manifest = json.loads((bundle / "stream_manifest.json").read_text())
    draft["review"]["audit_fraction"] = config["audit_fraction"]
    draft["sensitivity"]["review_budget_per_window"] = sorted(
        set(draft["sensitivity"]["review_budget_per_window"] + config["budgets"])
    )
    results = []
    paired_audits = {}
    for budget in config["budgets"]:
        for seed in config["seeds"]:
            for method in config["methods"]:
                out = args.output / f"{method}-b{budget}-s{seed}"
                current = deepcopy(settings)
                current["seed"] = seed
                current["selected"]["review_budget_per_window"] = budget
                factory = (
                    (lambda **kw: ClusterReviewSelector(embeddings=embeddings, **kw))
                    if method == "cluster"
                    else None
                )
                started = perf_counter()
                summary = replay_batch(
                    bundle=bundle,
                    stream=data / "stream.jsonl",
                    oracle=data / "oracle.jsonl",
                    output=out,
                    draft=draft,
                    settings=current,
                    training_policy=training,
                    limit=2000,
                    selector_factory=factory,
                    stop_on_retrain=False,
                )
                reviews = read_jsonl(out / "resolved-reviews.jsonl")
                selections = read_jsonl(out / "review-selection.jsonl")
                # Paired arms must sample precisely the same audit IDs per window.
                audit_ids = [
                    [
                        r["candidate"]["sample_id"]
                        for r in w["selected"]
                        if r["stratum"] == "RANDOM_AUDIT"
                    ]
                    for w in selections
                ]
                key = (budget, seed)
                if key in paired_audits:
                    assert audit_ids == paired_audits[key]
                else:
                    paired_audits[key] = audit_ids
                counts = Counter(
                    r["resolved_label"] for r in reviews if r["result"] == "NEW_INTENT"
                )
                first = summary["first_retrain_request"]
                snapshot_manifest = None
                if first:
                    snapshot_manifest = build_continual_training_snapshot(
                        output_dir=out / "snapshot",
                        champion_schema=schema,
                        parent_model={"model_version": manifest["model_version"]},
                        confirmed_new_rows=read_jsonl(out / "confirmed-new.jsonl"),
                        old_training_rows=read_jsonl(data / "initial_train_stage0.jsonl"),
                        validation_pool=read_jsonl(data / "validation_pool.jsonl"),
                        training_policy=training,
                        config=SnapshotConfig(
                            candidate_version=out.name,
                            data_version=out.name,
                            schema_version=out.name,
                            min_train_samples_per_new_intent=5,
                            min_total_new_train_samples=20,
                            replay_per_old_intent=10,
                        ),
                    )
                at = first["at_sequence"] if first else None
                metric = {
                    "method": method,
                    "budget": budget,
                    "seed": seed,
                    "events": summary["events_processed"],
                    "reviews_selected": summary["review_samples_selected"],
                    "reviews_resolved": len(reviews),
                    "reviews_pending": summary["review_samples_pending"],
                    "new_intents_discovered": len(counts),
                    "confirmed_new_samples": sum(counts.values()),
                    "ready_intents": sum(n >= 5 for n in counts.values()),
                    "samples_per_new_intent": dict(counts),
                    "first_retrain_at": at,
                    "reviews_at_first_retrain": sum(
                        r["released_at_sequence"] <= at for r in reviews
                    )
                    if at
                    else None,
                    "snapshot_new_intents": len(snapshot_manifest["new_intents"])
                    if snapshot_manifest
                    else None,
                    "snapshot_new_samples": sum(
                        snapshot_manifest["new_intent_train_counts"].values()
                    )
                    if snapshot_manifest
                    else None,
                    "elapsed_seconds": perf_counter() - started,
                }
                write_json(out / "comparison_metrics.json", metric)
                results.append(metric)
    # Oracle use here is post-hoc scoring only; never passed into either selector.
    oracle = read_jsonl(data / "oracle.jsonl")[:2000]
    truth = {r["true_intent"] for r in oracle} - set(manifest["intent_to_domain"]) - {"oos"}
    for row in results:
        row["missed_new_intents"] = sorted(truth - set(row["samples_per_new_intent"]))
        row["new_intent_coverage"] = row["new_intents_discovered"] / len(truth)
    report = {
        "config": config,
        "evaluation_mode": "development",
        "policy_frozen": False,
        "prediction_source": "frozen_gpu_batch",
        "embeddings_manifest_sha256": sha256_file(args.embeddings / "manifest.json"),
        "stream_manifest_sha256": sha256_file(bundle / "stream_manifest.json"),
        "oracle_sha256": sha256_file(data / "oracle.jsonl"),
        "available_new_intents": len(truth),
        "paired_random_audit_verified": True,
        "results": results,
    }
    write_json(args.output / "comparison.json", report)
    lines = [
        "# Review selection comparison",
        "",
        "Development; fixed V0 over 2,000 arrivals, no training after first trigger.",
        "",
        "| Method | Budget/window | Seed | Resolved | New intents | New samples | Ready intents | First retrain | Reviews at trigger |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['method']} | {r['budget']} | {r['seed']} | {r['reviews_resolved']} | {r['new_intents_discovered']} | {r['confirmed_new_samples']} | {r['ready_intents']} | {r['first_retrain_at']} | {r['reviews_at_first_retrain']} |"
        )
    (args.output / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
