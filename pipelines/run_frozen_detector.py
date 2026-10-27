"""Lock and compare train-reference detectors on five frozen cold-intent adapters."""

import argparse
import base64
import hashlib
import json
import zlib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score, roc_auc_score

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.evaluation.promotion import _wilson_upper
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.frozen_detector import novelty_scores, unit_matrix
from intent_mlops.retraining.intent_exclusion import expand_payload, row_id, validate_episode
from intent_mlops.retraining.pseudo_unknown import budget_threshold
from intent_mlops.retraining.tolerance_calibration import tolerance_threshold
from pipelines.run_intent_exclusion import (
    DEFAULT as PARENT,
)
from pipelines.run_intent_exclusion import (
    load_features,
    load_rows,
    measure,
    write_json,
)
from pipelines.run_intent_exclusion import (
    verify_lock as verify_parent,
)

DEFAULT = ROOT / "runtime/experiments/frozen-detector-development-v1"
CONFIG = ROOT / "configs/frozen_detector_development.yaml"
WORKER = ROOT / "kaggle/frozen_detector/run.py"
PARENT_OUTPUT = PARENT / "download/intent_exclusion"
PARENT_KERNEL = "trnhongxunlc/intent-exclusion-dev-20261007"


def prepare(destination=DEFAULT, owner="trnhongxunlc", slug="frozen-detector-dev-20261008"):
    if destination.exists():
        raise ValueError("Preserve existing experiment; never overwrite a lock")
    parent = verify_parent(PARENT)
    config = yaml.safe_load(CONFIG.read_text())
    complete = json.loads((PARENT_OUTPUT / "complete.json").read_text())
    if complete != {
        "lock_sha256": sha256_file(PARENT / "lock.json"),
        "episodes": parent["episode_names"],
    }:
        raise ValueError("Incomplete parent suite")
    execution = json.loads((PARENT_OUTPUT / "execution.json").read_text())
    if execution["script_sha256"] != sha256_file(PARENT / "job/run.py"):
        raise ValueError("Parent worker lineage mismatch")
    data = expand_payload(json.loads((PARENT / "payload.json").read_text()))
    truth = load_rows(PARENT / "audit_rows.jsonl")
    ids = [row_id(r) for r in truth]
    episodes = [e for e in data["episodes"] if e["name"] != "full_control"]
    if [e["name"] for e in episodes] != [f"fold_{i}" for i in range(1, 6)]:
        raise ValueError("Exactly five locked cold-intent folds required")
    parent_files, counts = {}, {}
    for episode in episodes:
        name = episode["name"]
        counts[name] = validate_episode(episode, data["evaluation"])["prototype"]
        load_features(PARENT_OUTPUT, PARENT, parent, name, ids)
        root = PARENT_OUTPUT / name
        paths = [
            p
            for p in (root / "stage1").iterdir()
            if p.name not in {"training_args.bin", "README.md"}
        ]
        paths += list((root / "features").iterdir())
        parent_files[name] = {str(p.relative_to(root)): sha256_file(p) for p in sorted(paths)}
    raw = json.dumps(
        {
            "reference": data["episodes"][0]["prototype"],
            "hidden_intents": {e["name"]: e["hidden_intents"] for e in episodes},
            "labels": {e["name"]: e["labels"] for e in episodes},
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode()
    plan = {
        "config": config,
        "model": parent["config"]["model"],
        "episodes": [e["name"] for e in episodes],
        "reference_counts": counts,
        "parent_files": parent_files,
        "parent_kernel": PARENT_KERNEL,
        "parent_lock_sha256": sha256_file(PARENT / "lock.json"),
        "parent_results_sha256": sha256_file(PARENT / "results.json"),
        "parent_complete_sha256": sha256_file(PARENT_OUTPUT / "complete.json"),
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
        "score_formulas": {
            "knn_mean_cosine": "mean of cosine distances to 5 nearest known train rows",
            "knn_density_ratio": "knn_mean_cosine / max(mean(train radii of query neighbors), 1e-6)",
            "train_radius": "mean distance to 5 nearest other train rows; excludes self",
        },
        "tie_policy": "ascending reference index at equal distance",
        "classification": "unchanged nearest prototype; only rejection score changes",
        "limitations": parent["limitations"]
        + [
            "detector formulas chosen after viewing previous development audit",
            "no score or k selection using this experiment's audit; primary fixed in advance",
            "primary screening is development only, not a champion/promotion gate",
            "known old/new F1 is prototype proxy; serving generation not measured",
            "exact dense cosine kNN costs more memory and compute than prototypes",
            "density ratio is custom, not LOF; sparse new intents may be affected",
        ],
    }
    sources = [
        CONFIG,
        WORKER,
        Path(__file__),
        ROOT / "src/intent_mlops/retraining/frozen_detector.py",
        ROOT / "src/intent_mlops/retraining/intent_exclusion.py",
        ROOT / "pipelines/run_intent_exclusion.py",
        ROOT / "src/intent_mlops/retraining/pseudo_unknown.py",
        ROOT / "src/intent_mlops/retraining/tolerance_calibration.py",
        ROOT / "src/intent_mlops/evaluation/promotion.py",
    ]
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "payload.json").write_bytes(raw)
    write_json(destination / "plan.json", plan)
    write_json(
        destination / "lock.json",
        {
            "locked_at": datetime.now(UTC).isoformat(),
            "mode": "frozen_adapter_detector_development",
            "promotion_eligible": False,
            "training_performed": False,
            "test_accessed": False,
            "additional_labels": 0,
            "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
            "artifact_sha256": {
                n: sha256_file(destination / n) for n in ["payload.json", "plan.json"]
            },
        },
    )
    rendered = WORKER.read_text().replace(
        "__FROZEN_DETECTOR_CONFIG__",
        json.dumps(
            {
                **plan,
                **config,
                "lock_sha256": sha256_file(destination / "lock.json"),
                "payload": base64.b64encode(zlib.compress(raw)).decode(),
            },
            sort_keys=True,
        ),
    )
    compile(rendered, "run.py", "exec")
    if len(rendered.encode()) >= 1_000_000:
        raise ValueError("Kaggle source exceeds 1 MB")
    job = destination / "job"
    job.mkdir()
    (job / "run.py").write_text(rendered)
    write_json(
        job / "kernel-metadata.json",
        {
            "id": f"{owner}/{slug}",
            "title": slug.replace("-", " ").title(),
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [],
            "kernel_sources": [PARENT_KERNEL],
            "competition_sources": [],
            "model_sources": [],
        },
    )
    write_json(
        destination / "job_manifest.json",
        {
            "lock_sha256": sha256_file(destination / "lock.json"),
            "artifact_sha256": {
                n: sha256_file(job / n) for n in ["run.py", "kernel-metadata.json"]
            },
        },
    )
    return plan


def verify_lock(destination=DEFAULT):
    parent = verify_parent(PARENT)
    lock = json.loads((destination / "lock.json").read_text())
    for name, sha in lock["source_sha256"].items():
        if sha256_file(ROOT / name) != sha:
            raise ValueError(f"Source changed after lock: {name}")
    for name, sha in lock["artifact_sha256"].items():
        if sha256_file(destination / name) != sha:
            raise ValueError(f"Artifact changed after lock: {name}")
    job = json.loads((destination / "job_manifest.json").read_text())
    if job["lock_sha256"] != sha256_file(destination / "lock.json"):
        raise ValueError("Job lock mismatch")
    for name, sha in job["artifact_sha256"].items():
        if sha256_file(destination / "job" / name) != sha:
            raise ValueError(f"Job changed after lock: {name}")
    plan = json.loads((destination / "plan.json").read_text())
    if plan["parent_lock_sha256"] != sha256_file(PARENT / "lock.json") or plan[
        "parent_results_sha256"
    ] != sha256_file(PARENT / "results.json"):
        raise ValueError("Parent experiment changed")
    return plan, parent


def evaluate_score(scores, nearest_labels, truth, calibration, hidden, parent):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(truth),) or not np.isfinite(scores).all():
        raise ValueError("Invalid novelty score vector")
    target = np.array([r["original_label"] for r in truth])
    pseudo, oos = np.isin(target, hidden), target == "oos"
    known, audit = ~(pseudo | oos), ~calibration
    alpha = parent["config"]["known_false_positive_budget"]
    confidence = parent["config"]["confidence"]
    calibration_scores = scores[known & calibration]
    tolerance, rank = tolerance_threshold(calibration_scores, alpha, confidence)
    result = {"calibration_known_n": len(calibration_scores), "tolerance_rank": rank, "methods": {}}
    for method, threshold in [
        ("current_quantile_3pct", budget_threshold(calibration_scores, alpha)),
        ("tolerance_95pct", tolerance),
    ]:
        flagged = scores >= threshold
        metrics = {
            "threshold": threshold,
            "ood_f1": f1_score((pseudo | oos)[audit], flagged[audit]),
        }
        for group, mask in [("known", known), ("pseudo", pseudo), ("true_oos", oos)]:
            mask = mask & audit
            n, k = int(mask.sum()), int(flagged[mask].sum())
            metrics[group] = {"n": n, "flagged": k, "rate": k / n if n else None}
        metrics["known_fpr_upper"] = _wilson_upper(
            metrics["known"]["flagged"],
            metrics["known"]["n"],
            confidence,
        )
        predicted = np.where(flagged, "oos", nearest_labels)
        for group in ["old", "new"]:
            retained = [l for l in parent[f"{group}_labels"] if l not in hidden]
            mask = audit & np.isin(target, retained)
            metrics[f"prototype_{group}_macro_f1"] = (
                f1_score(
                    target[mask],
                    predicted[mask],
                    labels=retained,
                    average="macro",
                    zero_division=0,
                )
                if retained
                else None
            )
        result["methods"][method] = metrics
    for group, positive in [("pseudo", pseudo), ("true_oos", oos)]:
        mask = audit & (known | positive)
        result[f"{group}_vs_known_auroc"] = roc_auc_score(positive[mask], scores[mask])
    return result


def load_reference(output, name, plan, lock_hash, expected_rows, dimension):
    root = output / name
    manifest = json.loads((root / "manifest.json").read_text())
    expected = {
        "episode": name,
        "lock_sha256": lock_hash,
        "payload_sha256": plan["payload_sha256"],
        "parent_lock_sha256": plan["parent_lock_sha256"],
        "adapter_sha256": plan["parent_files"][name]["stage1/adapter_model.safetensors"],
        "parent_files": plan["parent_files"][name],
        "reference_counts": plan["reference_counts"][name],
        "pooling": "last_prompt_token",
        "system_prompt": "stage0",
        "training_performed": False,
        "test_accessed": False,
        "evaluation_inference_performed": False,
        "audit_labels_accessed": False,
    }
    if any(manifest.get(k) != value for k, value in expected.items()):
        raise ValueError(f"Reference lineage mismatch: {name}")
    for key in ["prototype_parity_max_abs", "distance_parity_max_abs"]:
        if not np.isfinite(manifest[key]) or not 0 <= manifest[key] <= plan["config"][key]:
            raise ValueError(f"Reference parity mismatch: {name}")
    required = {"reference_embeddings.npy", "reference_ids.json", "reference_labels.json"}
    if set(manifest["artifact_sha256"]) != required:
        raise ValueError("Incomplete reference manifest")
    for file, sha in manifest["artifact_sha256"].items():
        if sha256_file(root / file) != sha:
            raise ValueError(f"Reference artifact changed: {name}/{file}")
    if json.loads((root / "reference_ids.json").read_text()) != [row_id(r) for r in expected_rows]:
        raise ValueError("Reference row alignment mismatch")
    if json.loads((root / "reference_labels.json").read_text()) != [
        r["label"] for r in expected_rows
    ]:
        raise ValueError("Reference labels mismatch")
    reference = unit_matrix(np.load(root / "reference_embeddings.npy", allow_pickle=False))
    if reference.shape != (len(expected_rows), dimension):
        raise ValueError("Invalid reference embedding shape")
    return reference, manifest


def analyze(destination=DEFAULT, output=None):
    if (destination / "results.json").exists():
        raise ValueError("Preserve existing results")
    plan, parent = verify_lock(destination)
    output = output or destination / "download/frozen_detector"
    lock_hash = sha256_file(destination / "lock.json")
    if json.loads((output / "complete.json").read_text()) != {
        "lock_sha256": lock_hash,
        "episodes": plan["episodes"],
    }:
        raise ValueError("Incomplete or mismatched extraction")
    if json.loads((output / "execution.json").read_text())["script_sha256"] != sha256_file(
        destination / "job/run.py"
    ):
        raise ValueError("Executed worker changed")
    data = json.loads((destination / "payload.json").read_text())
    truth = load_rows(PARENT / "audit_rows.jsonl")
    ids = [row_id(r) for r in truth]
    calibration = np.isin(ids, parent["calibration_ids"])
    target = np.array([r["original_label"] for r in truth])
    folds, score_artifacts = [], {}
    score_folder = destination / "scores"
    score_folder.mkdir(exist_ok=False)
    for name in plan["episodes"]:
        print(f"Scoring {name} from retained train references", flush=True)
        hidden = data["hidden_intents"][name]
        matrix, labels = load_features(PARENT_OUTPUT, PARENT, parent, name, ids)
        for file, sha in plan["parent_files"][name].items():
            if sha256_file(PARENT_OUTPUT / name / file) != sha:
                raise ValueError("Locked parent feature/tokenizer changed")
        query = unit_matrix(
            np.load(PARENT_OUTPUT / name / "features/embeddings.npy", allow_pickle=False)
        )
        expected_rows = [r for r in data["reference"] if r["label"] not in hidden]
        reference, manifest = load_reference(
            output, name, plan, lock_hash, expected_rows, query.shape[1]
        )
        scores = novelty_scores(
            reference,
            query,
            k=plan["config"]["neighbors"],
            density_floor=plan["config"]["density_floor"],
        )
        scores["prototype_cosine"] = matrix.min(1).astype(float)
        nearest_labels = np.asarray(labels)[matrix.argmin(1)]
        arms = {
            key: evaluate_score(value, nearest_labels, truth, calibration, hidden, parent)
            for key, value in scores.items()
        }
        original = measure(matrix, labels, truth, calibration, hidden, parent)
        if original["methods"] != arms["prototype_cosine"]["methods"]:
            raise ValueError("Baseline metric implementation drift")
        baseline = arms["prototype_cosine"]["methods"]["current_quantile_3pct"]
        selected = arms[plan["config"]["primary_score"]]["methods"][
            plan["config"]["primary_calibration"]
        ]
        base_flags = scores["prototype_cosine"] >= baseline["threshold"]
        selected_flags = scores[plan["config"]["primary_score"]] >= selected["threshold"]
        paired = []
        for label in hidden:
            mask = (~calibration) & (target == label)
            paired.append(
                {
                    "label": label,
                    "n": int(mask.sum()),
                    "baseline_detected": int((base_flags & mask).sum()),
                    "primary_detected": int((selected_flags & mask).sum()),
                    "lost": int((base_flags & ~selected_flags & mask).sum()),
                    "gained": int((~base_flags & selected_flags & mask).sum()),
                }
            )
        path = score_folder / f"{name}.npz"
        np.savez(path, event_ids=np.asarray(ids), **scores)
        score_artifacts[str(path.relative_to(destination))] = sha256_file(path)
        folds.append(
            {
                "episode": name,
                "hidden_intents": hidden,
                "arms": arms,
                "paired_pseudo": paired,
                "reference_parity": {
                    k: manifest[k] for k in ["prototype_parity_max_abs", "distance_parity_max_abs"]
                },
            }
        )
    aggregate = {}
    for arm in folds[0]["arms"]:
        aggregate[arm] = {}
        for method in folds[0]["arms"][arm]["methods"]:
            rows = [f["arms"][arm]["methods"][method] for f in folds]
            detected = sum(r["pseudo"]["flagged"] for r in rows)
            n = sum(r["pseudo"]["n"] for r in rows)
            aggregate[arm][method] = {
                "pseudo_detected": detected,
                "pseudo_n": n,
                "pseudo_recall": detected / n,
                "known_fpr_upper_all_folds_below_3pct": all(
                    r["known_fpr_upper"] < 0.03 for r in rows
                ),
                "ood_f1_by_fold": [r["ood_f1"] for r in rows],
            }
    primary, method = plan["config"]["primary_score"], plan["config"]["primary_calibration"]
    selected = [f["arms"][primary]["methods"][method] for f in folds]
    baselines = [f["arms"]["prototype_cosine"]["methods"]["current_quantile_3pct"] for f in folds]
    screening = {
        "known_fpr_upper_all_folds_below_3pct": all(r["known_fpr_upper"] < 0.03 for r in selected),
        "pseudo_detected_total_exceeds_745": sum(r["pseudo"]["flagged"] for r in selected) > 745,
        "ood_f1_each_fold_at_least_baseline_quantile": all(
            a["ood_f1"] >= b["ood_f1"] for a, b in zip(selected, baselines, strict=True)
        ),
        "prototype_old_new_macro_f1_each_fold_at_least_baseline_quantile": all(
            a[f"prototype_{g}_macro_f1"] >= b[f"prototype_{g}_macro_f1"]
            for a, b in zip(selected, baselines, strict=True)
            for g in ["old", "new"]
        ),
    }
    report = {
        "mode": "frozen_adapter_detector_development",
        "promotion_eligible": False,
        "lock_sha256": lock_hash,
        "training_performed": False,
        "additional_labels": 0,
        "test_accessed": False,
        "primary_score": primary,
        "primary_calibration": method,
        "aggregate": aggregate,
        "folds": folds,
        "primary_screening": screening,
        "primary_screening_passed": all(screening.values()),
        "serving_generative_f1_measured": False,
        "score_artifact_sha256": score_artifacts,
        "limitations": plan["limitations"],
    }
    write_json(destination / "results.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "analyze"])
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        plan = prepare(args.experiment_dir)
        print(
            json.dumps({"prepared": str(args.experiment_dir), "counts": plan["reference_counts"]})
        )
    elif args.action == "verify":
        verify_lock(args.experiment_dir)
        print("Frozen detector lock and parent suite verified")
    else:
        result = analyze(args.experiment_dir, args.output)
        print(json.dumps({k: result[k] for k in ["aggregate", "primary_screening"]}, indent=2))


if __name__ == "__main__":
    main()
