"""Lock, score, then audit one CPU boundary on five frozen masked-CE adapters."""

import argparse
import json
import platform
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
import sklearn
import threadpoolctl
import yaml
from threadpoolctl import threadpool_limits

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.frozen_boundary import fit_boundary
from intent_mlops.retraining.intent_exclusion import expand_payload, row_id, validate_episode
from pipelines.analyze_contrastive_stage1 import (
    measure_candidate,
    require_fields,
    validate_features,
    validate_training,
)
from pipelines.run_contrastive_stage1 import DEFAULT as SOURCE
from pipelines.run_contrastive_stage1 import PARENT as COLD
from pipelines.run_contrastive_stage1 import verify_lock as verify_source
from pipelines.run_intent_exclusion import load_rows

DEFAULT = ROOT / "runtime/experiments/frozen-boundary-development-v1"
CONFIG = ROOT / "configs/frozen_boundary_development.yaml"
BASELINE = "prototype_cosine"
PRIMARY = "pca_shrunk_diagonal_mahalanobis"


def write_new_json(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def environment():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "threadpoolctl": threadpoolctl.__version__,
    }


def source_context():
    plan, parent = verify_source(SOURCE)
    output = SOURCE / "download/contrastive_stage1"
    lock_hash = sha256_file(SOURCE / "lock.json")
    require_fields(
        json.loads((output / "complete.json").read_text()),
        {"lock_sha256": lock_hash, "episodes": plan["episodes"], "arms": plan["arms"]},
        "Incomplete source suite",
    )
    require_fields(
        json.loads((output / "execution.json").read_text()),
        {"script_sha256": sha256_file(SOURCE / "job/run.py"), "world_size_per_arm": 1},
        "Source execution lineage mismatch",
    )
    data = expand_payload(json.loads((SOURCE / "payload.json").read_text()))
    if [e["name"] for e in data["episodes"]] != [f"fold_{i}" for i in range(1, 6)]:
        raise ValueError("Require exactly the five original cold folds")
    if parent["calibration_ids"] != plan["calibration_ids"]:
        raise ValueError("Source calibration partition mismatch")
    return plan, parent, data, output, lock_hash


def validate_source_fold(episode, context):
    plan, _, data, output, lock_hash = context
    name = episode["name"]
    if validate_episode(episode, data["evaluation"]) != plan["episode_counts"][name]:
        raise ValueError("Source training corpus changed")
    root = output / name / "masked_ce"
    train = validate_training(root, name, "masked_ce", plan, episode, lock_hash)
    if train["skipped_optimizer_steps"] != 0:
        raise ValueError("Require valid masked-CE source with zero skipped updates")
    ids = [row_id(r) for r in data["evaluation"]]
    matrix, generated, numerical = validate_features(
        root, name, "masked_ce", plan, episode, ids, train, lock_hash
    )
    return root / "features", matrix, generated, numerical


def prepare(destination=DEFAULT):
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Preserve existing experiment; never overwrite a lock")
    config = yaml.safe_load(CONFIG.read_text())
    context = source_context()
    source_plan, parent, data, output, _ = context
    require_fields(
        config,
        {
            "source_arm": "masked_ce",
            "folds": 5,
            "promotion_eligible": False,
            "test_access": False,
            "baseline_score": BASELINE,
            "primary_score": PRIMARY,
            "primary_calibration": "tolerance_95pct",
            "diagnostic_calibration": "current_quantile_3pct",
            "known_false_positive_budget": parent["config"]["known_false_positive_budget"],
            "confidence": parent["config"]["confidence"],
        },
        "Invalid boundary protocol",
    )
    input_paths = [
        SOURCE / name for name in ["lock.json", "plan.json", "payload.json", "results.json"]
    ] + [output / "complete.json", output / "execution.json", COLD / "audit_rows.jsonl"]
    numerical_audits = {}
    with threadpool_limits(limits=config["cpu_threads"]):
        for episode in data["episodes"]:
            features, _, _, numerical = validate_source_fold(episode, context)
            numerical_audits[episode["name"]] = numerical
            input_paths.extend(sorted(features.iterdir()))
            input_paths.extend(
                features.parent / "adapter" / name
                for name in [
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "training_manifest.json",
                ]
            )
    source_paths = [
        CONFIG,
        Path(__file__).resolve(),
        ROOT / "src/intent_mlops/retraining/frozen_boundary.py",
        ROOT / "tests/test_frozen_boundary.py",
        ROOT / "docs/frozen-boundary-protocol.md",
        ROOT / "pipelines/analyze_contrastive_stage1.py",
        ROOT / "pipelines/run_contrastive_stage1.py",
        ROOT / "pipelines/run_frozen_detector.py",
        ROOT / "pipelines/run_intent_exclusion.py",
        ROOT / "src/intent_mlops/retraining/frozen_detector.py",
        ROOT / "src/intent_mlops/retraining/intent_exclusion.py",
        ROOT / "src/intent_mlops/retraining/pseudo_unknown.py",
        ROOT / "src/intent_mlops/retraining/tolerance_calibration.py",
        ROOT / "src/intent_mlops/evaluation/promotion.py",
    ]
    plan = {
        "config": config,
        "environment": environment(),
        "source_experiment": str(SOURCE.relative_to(ROOT)),
        "episodes": source_plan["episodes"],
        "evaluation_ids": [row_id(r) for r in data["evaluation"]],
        "calibration_ids": parent["calibration_ids"],
        "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in source_paths},
        "input_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in input_paths},
        "source_numerical_audits": numerical_audits,
        "selection": "one fixed candidate; no audit-based configuration or checkpoint selection",
        "classification": "unchanged actual masked-CE generated labels for both scores",
        "fitting": "PCA, centroids and within-class variances use retained known train only",
        "limitations": [
            "reused development calibration/audit, not independent confirmation",
            "five cold-intent folds share known and true OOS rows; no pooled independent CI",
            "per-fold Wilson bounds are not a simultaneous or live-traffic guarantee",
            "PCA may discard useful novelty directions; sparse-class variance remains uncertain",
            "statistical anisotropic probe, not a reproduction of learned EliDecide boundaries",
            "projection and boundary change together; this comparison does not isolate their effects",
            "one predeclared configuration; a negative result does not rule out all boundaries",
        ],
    }
    destination.mkdir(parents=True, exist_ok=False)
    write_new_json(destination / "plan.json", plan)
    write_new_json(
        destination / "lock.json",
        {
            "locked_at": datetime.now(UTC).isoformat(),
            "mode": "frozen_ce_boundary_cpu_development",
            "promotion_eligible": False,
            "test_accessed": False,
            "adapter_training_performed": False,
            "additional_labels": 0,
            "plan_sha256": sha256_file(destination / "plan.json"),
        },
    )
    return plan


def verify_lock(destination=DEFAULT):
    destination = Path(destination)
    lock = json.loads((destination / "lock.json").read_text())
    if lock["plan_sha256"] != sha256_file(destination / "plan.json"):
        raise ValueError("Boundary plan changed after lock")
    plan = json.loads((destination / "plan.json").read_text())
    for category in ["source_sha256", "input_sha256"]:
        for name, sha in plan[category].items():
            if sha256_file(ROOT / name) != sha:
                raise ValueError(f"Locked {category} changed: {name}")
    if plan["environment"] != environment():
        raise ValueError("Numerical environment changed after lock")
    verify_source(SOURCE)
    return plan


def score(destination=DEFAULT):
    """Complete every train-only fit and freeze all scores before opening audit labels."""
    destination = Path(destination)
    if (destination / "scoring").exists() or (destination / "scores_manifest.json").exists():
        raise ValueError("Preserve existing scoring artifacts")
    plan = verify_lock(destination)
    config = plan["config"]
    context = source_context()
    folder = destination / "scoring"
    folder.mkdir(exist_ok=False)
    started = time.perf_counter()
    manifests, hashes = {}, {}
    with threadpool_limits(limits=config["cpu_threads"]):
        numerical_runtime = threadpoolctl.threadpool_info()
        for episode in context[2]["episodes"]:
            name = episode["name"]
            print(f"Fitting train-only boundary and freezing scores: {name}", flush=True)
            features, matrix, generated, numerical = validate_source_fold(episode, context)
            reference = np.load(features / "reference_embeddings.npy", allow_pickle=False)
            query = np.load(features / "embeddings.npy", allow_pickle=False)
            t0 = time.perf_counter()
            model = fit_boundary(
                reference,
                [r["label"] for r in episode["prototype"]],
                episode["labels"],
                seed=config["seed"],
                **config["boundary"],
            )
            fit_seconds = time.perf_counter() - t0
            t0 = time.perf_counter()
            primary, assigned = model.score(query)
            score_seconds = time.perf_counter() - t0
            np.savez(folder / f"{name}.model.npz", **asdict(model))
            np.savez(
                folder / f"{name}.scores.npz",
                event_ids=np.asarray(plan["evaluation_ids"]),
                generated_labels=generated,
                boundary_assigned_labels=model.labels[assigned],
                **{BASELINE: matrix.min(axis=1).astype(float), PRIMARY: primary},
            )
            for suffix in ["model", "scores"]:
                relative = f"scoring/{name}.{suffix}.npz"
                hashes[relative] = sha256_file(destination / relative)
            manifests[name] = {
                "fit_seconds": fit_seconds,
                "score_seconds": score_seconds,
                "reference_n": len(reference),
                "evaluation_n": len(query),
                "labels": episode["labels"],
                "hidden_intents": episode["hidden_intents"],
                "reference_counts": model.counts.tolist(),
                "pca_explained_variance_ratio_sum": float(model.explained_variance_ratio.sum()),
                "numerical_audit": numerical,
            }
            print(f"  {name}: fit {fit_seconds:.2f}s, score {score_seconds:.2f}s", flush=True)
    manifest = {
        "lock_sha256": sha256_file(destination / "lock.json"),
        "completed_at": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - started,
        "adapter_training_performed": False,
        "gpu_used": False,
        "audit_labels_used_for_scoring": False,
        "artifact_sha256": hashes,
        "folds": manifests,
        "numerical_runtime": numerical_runtime,
    }
    write_new_json(destination / "scores_manifest.json", manifest)
    return manifest


def verify_scores(destination, plan):
    manifest = json.loads((destination / "scores_manifest.json").read_text())
    if manifest["lock_sha256"] != sha256_file(destination / "lock.json"):
        raise ValueError("Scoring lock mismatch")
    required = {
        f"scoring/{n}.{suffix}.npz" for n in plan["episodes"] for suffix in ["model", "scores"]
    }
    if set(manifest["artifact_sha256"]) != required or set(manifest["folds"]) != set(
        plan["episodes"]
    ):
        raise ValueError("Incomplete scoring suite")
    for name, sha in manifest["artifact_sha256"].items():
        if sha256_file(destination / name) != sha:
            raise ValueError(f"Scoring artifact changed: {name}")
    return manifest


def paired_rows(ids, target, calibration, hidden, baseline, candidate):
    """Save discordant IDs and by-intent counts without treating repeated folds as IID."""
    ids, target = np.asarray(ids), np.asarray(target)
    pseudo = ~calibration & np.isin(target, hidden)
    known = ~calibration & ~np.isin(target, [*hidden, "oos"])
    groups = {
        "lost": pseudo & baseline & ~candidate,
        "gained": pseudo & ~baseline & candidate,
        "both_detected": pseudo & baseline & candidate,
        "both_missed": pseudo & ~baseline & ~candidate,
        "known_newly_rejected": known & ~baseline & candidate,
        "known_spared": known & baseline & ~candidate,
    }
    return {
        "counts": {name: int(mask.sum()) for name, mask in groups.items()},
        "ids": {
            name: ids[mask].tolist()
            for name, mask in groups.items()
            if name not in {"both_detected", "both_missed"}
        },
        "by_pseudo_intent": {
            label: {
                name: int((mask & (target == label)).sum())
                for name, mask in groups.items()
                if not name.startswith("known_")
            }
            for label in hidden
        },
    }


def screening_checks(folds, config):
    method = config["primary_calibration"]
    baseline = [f["scores"][BASELINE]["methods"][method] for f in folds]
    candidate = [f["scores"][PRIMARY]["methods"][method] for f in folds]
    return {
        "known_fpr_upper_all_folds_below_3pct": all(
            r["known_fpr_upper"] < config["screening"]["known_fpr_upper_all_folds_below"]
            for r in candidate
        ),
        "pseudo_total_strictly_above_matched_ce": sum(r["pseudo"]["flagged"] for r in candidate)
        > sum(r["pseudo"]["flagged"] for r in baseline),
        "ood_f1_each_fold_at_least_matched_ce": all(
            a["ood_f1"] >= b["ood_f1"] for a, b in zip(candidate, baseline, strict=True)
        ),
        "generated_old_new_f1_each_fold_at_least_matched_ce": all(
            a[f"generated_{g}_macro_f1"] >= b[f"generated_{g}_macro_f1"]
            for a, b in zip(candidate, baseline, strict=True)
            for g in ["old", "new"]
        ),
    }


def analyze(destination=DEFAULT):
    destination = Path(destination)
    if (destination / "results.json").exists():
        raise ValueError("Preserve existing results")
    plan = verify_lock(destination)
    manifest = verify_scores(destination, plan)
    _, parent = verify_source(SOURCE)
    # No fitting or configuration selection is permitted below this point.
    truth = load_rows(COLD / "audit_rows.jsonl")
    ids = [row_id(r) for r in truth]
    if ids != plan["evaluation_ids"] or len(ids) != len(set(ids)):
        raise ValueError("Audit ID alignment mismatch")
    calibration = np.isin(ids, plan["calibration_ids"])
    target = np.asarray([r["original_label"] for r in truth])
    previous = json.loads((SOURCE / "results.json").read_text())
    if previous["lock_sha256"] != sha256_file(SOURCE / "lock.json"):
        raise ValueError("Source result lineage mismatch")
    old_folds = {f["episode"]: f for f in previous["folds"]}
    folds = []
    for name in plan["episodes"]:
        info = manifest["folds"][name]
        with np.load(destination / f"scoring/{name}.scores.npz", allow_pickle=False) as cached:
            if cached["event_ids"].tolist() != ids:
                raise ValueError("Scored evaluation ID alignment mismatch")
            generated = cached["generated_labels"]
            expected = load_rows(
                SOURCE / f"download/contrastive_stage1/{name}/masked_ce/features/"
                "generated_predictions.jsonl"
            )
            if generated.tolist() != [r["generated_label"] for r in expected]:
                raise ValueError("Frozen generated predictions changed")
            metrics = {}
            for score_name in [BASELINE, PRIMARY]:
                metrics[score_name], _ = measure_candidate(
                    cached[score_name][:, None],
                    generated,
                    truth,
                    calibration,
                    info["hidden_intents"],
                    parent,
                )
            # Exact metric parity detects accidental data, threshold, or label changes.
            if metrics[BASELINE] != old_folds[name]["arms"]["masked_ce"]:
                raise ValueError(f"Matched CE baseline metrics differ: {name}")
            metrics[PRIMARY]["prediction_source"] = (
                "unchanged_actual_masked_ce_generation_then_pca_boundary_rejection"
            )
            paired = {}
            for method in metrics[BASELINE]["methods"]:
                paired[method] = paired_rows(
                    ids,
                    target,
                    calibration,
                    info["hidden_intents"],
                    cached[BASELINE] >= metrics[BASELINE]["methods"][method]["threshold"],
                    cached[PRIMARY] >= metrics[PRIMARY]["methods"][method]["threshold"],
                )
        folds.append({"episode": name, "scores": metrics, "paired": paired})
    aggregate = {}
    for score_name in [BASELINE, PRIMARY]:
        aggregate[score_name] = {}
        for method in folds[0]["scores"][score_name]["methods"]:
            rows = [f["scores"][score_name]["methods"][method] for f in folds]
            total, n = (
                sum(r["pseudo"]["flagged"] for r in rows),
                sum(r["pseudo"]["n"] for r in rows),
            )
            aggregate[score_name][method] = {
                "pseudo_detected": total,
                "pseudo_n": n,
                "pseudo_recall": total / n,
                "folds_known_fpr_upper_below_3pct": sum(r["known_fpr_upper"] < 0.03 for r in rows),
            }
    checks = screening_checks(folds, plan["config"])
    report = {
        "mode": "frozen_ce_boundary_cpu_development",
        "completed_at": datetime.now(UTC).isoformat(),
        "lock_sha256": sha256_file(destination / "lock.json"),
        "scores_manifest_sha256": sha256_file(destination / "scores_manifest.json"),
        "adapter_training_performed": False,
        "gpu_used": False,
        "additional_labels": 0,
        "test_accessed": False,
        "promotion_eligible": False,
        "source_baseline_metric_parity": True,
        "generated_label_f1_measured": True,
        "primary_calibration": plan["config"]["primary_calibration"],
        "aggregate": aggregate,
        "folds": folds,
        "primary_screening": checks,
        "primary_screening_passed": all(checks.values()),
        "limitations": plan["limitations"],
    }
    write_new_json(destination / "results.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "score", "analyze"])
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.action == "prepare":
        plan = prepare(args.experiment_dir)
        print(json.dumps({"prepared": str(args.experiment_dir), "config": plan["config"]}))
    elif args.action == "verify":
        plan = verify_lock(args.experiment_dir)
        if (args.experiment_dir / "scores_manifest.json").exists():
            verify_scores(args.experiment_dir, plan)
        print("Boundary lock, source lineage and available scoring artifacts verified")
    elif args.action == "score":
        result = score(args.experiment_dir)
        print(json.dumps({"scoring_complete": True, "wall_seconds": result["wall_seconds"]}))
    else:
        result = analyze(args.experiment_dir)
        print(json.dumps({k: result[k] for k in ["aggregate", "primary_screening"]}, indent=2))


if __name__ == "__main__":
    main()
