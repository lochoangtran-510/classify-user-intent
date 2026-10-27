"""Lock, prepare and analyze a fresh-adapter intent-exclusion development suite."""

import argparse
import base64
import hashlib
import json
import zlib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, roc_auc_score

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.evaluation.promotion import _wilson_upper
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.intent_exclusion import (
    make_episode,
    normalized_text,
    row_id,
    validate_episode,
)
from intent_mlops.retraining.pseudo_unknown import budget_threshold
from intent_mlops.retraining.tolerance_calibration import tolerance_threshold

DEFAULT = ROOT / "runtime/experiments/intent-exclusion-development-v4"
SNAPSHOT = ROOT / "runtime/modal/live/sessions/20260913T091311-75b24ac1/snapshot"
PREVIOUS = ROOT / "runtime/kaggle/prepared-pseudo-unknown/plan.json"
VALIDATION = (
    ROOT / "runtime/kaggle/cluster20-evaluation/candidate_evaluation/validation_predictions.parquet"
)
STAGE0 = ROOT / "data/processed/clinc_cgid_90_20_20_20_v1/initial_train_stage0.jsonl"
CONFIG = ROOT / "configs/intent_exclusion_development.yaml"
HELPER = ROOT / "src/intent_mlops/retraining/intent_exclusion.py"
TEMPLATE = ROOT / "kaggle/intent_exclusion/run.py"


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def canonical_rows(rows):
    return [{"source_sample_id": row_id(r), "text": r["text"], "label": r["label"]} for r in rows]


def prepare(destination=DEFAULT, owner="trnhongxunlc", slug="intent-exclusion-dev-20261007"):
    if destination.exists():
        raise ValueError("Preserve the existing lock; use its prepared job")
    config = yaml.safe_load(CONFIG.read_text())
    previous = json.loads(PREVIOUS.read_text())
    if sha256_file(VALIDATION) != previous["validation_sha256"]:
        raise ValueError("Previous validation lineage mismatch")
    if config["folds"] != len(previous["folds"]):
        raise ValueError("Keep the predeclared five folds")
    policy = yaml.safe_load((ROOT / "configs/promotion_development.yaml").read_text())
    if config["known_false_positive_budget"] != policy["selected"]["known_fpr_budget"]:
        raise ValueError("Budget differs from existing development policy")
    if config["checkpoint_selection"] != "fixed_final_epoch_no_validation":
        raise ValueError("No validation checkpoint selection in these episodes")
    frame = pd.read_parquet(VALIDATION)
    truth = frame[["source_sample_id", "text", "original_label", "category"]].to_dict("records")
    if set(frame.category) != {"known", "true_oos"}:
        raise ValueError("Only already-unlocked validation is allowed")
    labels = previous["labels"]
    if {r["original_label"] for r in truth if r["category"] == "known"} != set(labels):
        raise ValueError("Validation label space mismatch")
    folds = previous["folds"]
    if sorted(l for fold in folds for l in fold) != sorted(labels):
        raise ValueError("Folds must partition all unlocked intents exactly once")
    calibration = previous["calibration_ids"]
    if not set(calibration) < {row_id(r) for r in truth} or len(calibration) != len(
        set(calibration)
    ):
        raise ValueError("Invalid calibration IDs")
    public = [{"source_sample_id": row_id(r), "text": r["text"]} for r in truth]
    stage0 = canonical_rows(load_rows(STAGE0))
    new = canonical_rows(load_rows(SNAPSHOT / "train.jsonl"))
    replay = canonical_rows(load_rows(SNAPSHOT / "replay.jsonl"))
    evaluation_text = {normalized_text(r) for r in public}
    removed = {}
    cleaned = []
    for name, rows in [("stage0", stage0), ("new_train", new), ("replay", replay)]:
        removed[name] = [row_id(r) for r in rows if normalized_text(r) in evaluation_text]
        cleaned.append([r for r in rows if normalized_text(r) not in evaluation_text])
    stage0, new, replay = cleaned
    old_labels = sorted({r["label"] for r in stage0} - {"oos"})
    new_labels = sorted({r["label"] for r in new})
    if set(old_labels) & set(new_labels) or set(old_labels + new_labels) != set(labels):
        raise ValueError("Stage0/new training label lineage mismatch")
    episodes = [make_episode("full_control", [], labels, stage0, new, replay)] + [
        make_episode(f"fold_{i + 1}", hidden, labels, stage0, new, replay)
        for i, hidden in enumerate(folds)
    ]
    counts = {e["name"]: validate_episode(e, public) for e in episodes}
    raw = json.dumps(
        {
            "episodes": [
                {"name": e["name"], "hidden_intents": e["hidden_intents"]} for e in episodes
            ],
            "labels": labels,
            "corpora": {"stage0": stage0, "new_train": new, "replay": replay},
            "evaluation": public,
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode()
    payload_hash = hashlib.sha256(raw).hexdigest()
    plan = {
        "config": config,
        "folds": folds,
        "labels": labels,
        "old_labels": old_labels,
        "new_labels": new_labels,
        "calibration_ids": sorted(calibration),
        "counts": counts,
        "episode_names": [e["name"] for e in episodes],
        "payload_sha256": payload_hash,
        "excluded_text_overlap_ids": removed,
        "contrasts": {
            "prototype": "full_control/full_bank versus full_control/masked_bank",
            "adapter_exposure": "full_control/masked_bank versus excluded_adapter/retained_bank",
        },
        "limitations": [
            "reused validation development; not independent confirmation or promotion",
            "unseen means excluded from benchmark fine-tuning, not foundation pretraining",
            "full control uses fixed final epochs, not the historical selected V1 checkpoint",
            "intent removal changes sample counts/optimizer steps and global representation",
            "known/OOS rows and full control repeat across folds; no pooled independent CI",
            "one training seed; this study cannot isolate replay strategy causally",
            "prototype classification F1 is not serving generative-label F1 or a promotion gate",
        ],
    }
    # All validation checks above run before creating an immutable experiment folder.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "payload.json").write_bytes(raw)
    write_json(destination / "plan.json", plan)
    (destination / "audit_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in truth))
    sources = [
        PREVIOUS,
        VALIDATION,
        STAGE0,
        SNAPSHOT / "train.jsonl",
        SNAPSHOT / "replay.jsonl",
        CONFIG,
        HELPER,
        TEMPLATE,
        Path(__file__),
        ROOT / "src/intent_mlops/retraining/pseudo_unknown.py",
        ROOT / "src/intent_mlops/retraining/tolerance_calibration.py",
        ROOT / "src/intent_mlops/evaluation/promotion.py",
        ROOT / "configs/promotion_development.yaml",
    ]
    lock = {
        "locked_at": datetime.now(UTC).isoformat(),
        "mode": "fresh_adapter_intent_exclusion_development",
        "promotion_eligible": False,
        "test_access": False,
        "additional_labels": 0,
        "planned_training_episodes": len(episodes),
        "planned_training_phases": 2 * len(episodes),
        "screening": "descriptive paired contrasts only; no winner selection or gate change",
        "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
        "artifact_sha256": {
            n: sha256_file(destination / n)
            for n in ["payload.json", "plan.json", "audit_rows.jsonl"]
        },
    }
    write_json(destination / "lock.json", lock)
    job_config = dict(
        config,
        lock_sha256=sha256_file(destination / "lock.json"),
        payload_sha256=payload_hash,
        payload=base64.b64encode(zlib.compress(raw)).decode(),
    )
    script = TEMPLATE.read_text().replace("__EPISODE_VALIDATION_SOURCE__", repr(HELPER.read_text()))
    script = script.replace("__INTENT_EXCLUSION_CONFIG__", json.dumps(job_config, sort_keys=True))
    compile(script, "run.py", "exec")
    if len(script.encode()) >= 1_000_000:
        raise ValueError("Rendered Kaggle source must be smaller than 1 MB")
    job = destination / "job"
    job.mkdir()
    (job / "run.py").write_text(script)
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
            "kernel_sources": [],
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


def verify_lock(destination):
    lock = json.loads((destination / "lock.json").read_text())
    for name, expected in lock["source_sha256"].items():
        if sha256_file(ROOT / name) != expected:
            raise ValueError(f"Source changed after lock: {name}")
    for name, expected in lock["artifact_sha256"].items():
        if sha256_file(destination / name) != expected:
            raise ValueError(f"Locked artifact changed: {name}")
    job = json.loads((destination / "job_manifest.json").read_text())
    if job["lock_sha256"] != sha256_file(destination / "lock.json"):
        raise ValueError("Job lock mismatch")
    for name, expected in job["artifact_sha256"].items():
        if sha256_file(destination / "job" / name) != expected:
            raise ValueError(f"Job changed after lock: {name}")
    return json.loads((destination / "plan.json").read_text())


def load_features(output, destination, plan, episode, ids):
    root = output / episode
    lock_hash = sha256_file(destination / "lock.json")
    parent_hash = None
    for stage in ["stage0", "stage1"]:
        train = root / stage
        manifest = json.loads((train / "training_manifest.json").read_text())
        digest = sha256_file(train / "adapter_model.safetensors")
        hyper = plan["config"]["training"]
        count = sum(plan["counts"][episode][stage].values())
        expected_steps = (
            int(np.ceil(count / hyper["target_effective_batch_size"])) * hyper[f"{stage}_epochs"]
        )
        expected_hidden = [] if episode == "full_control" else plan["folds"][int(episode[-1]) - 1]
        if (
            manifest["episode"] != episode
            or manifest["stage"] != stage
            or manifest["lock_sha256"] != lock_hash
            or manifest["payload_sha256"] != plan["payload_sha256"]
            or manifest["adapter_sha256"] != digest
            or manifest["adapter_config_sha256"] != sha256_file(train / "adapter_config.json")
            or manifest["parent_adapter_sha256"] != parent_hash
            or manifest["counts"] != plan["counts"][episode][stage]
            or manifest["hidden_intents"] != expected_hidden
            or manifest["base_revision"] != plan["config"]["model"]["revision"]
            or manifest["checkpoint_selection"] != "fixed_final_epoch_no_validation"
            or manifest["optimizer_steps"] != expected_steps
            or manifest["final_epoch"] != hyper[f"{stage}_epochs"]
            or manifest["initialization"]
            != ("fresh_base_lora" if stage == "stage0" else "own_episode_stage0")
            or manifest["validation_accessed"]
            or manifest["test_accessed"]
        ):
            raise ValueError(f"Invalid training lineage: {episode}/{stage}")
        parent_hash = digest
    features = root / "features"
    manifest = json.loads((features / "manifest.json").read_text())
    if (
        manifest["lock_sha256"] != lock_hash
        or manifest["payload_sha256"] != plan["payload_sha256"]
        or manifest["episode"] != episode
        or manifest["adapter_sha256"] != parent_hash
        or manifest["prototype_counts"] != plan["counts"][episode]["prototype"]
        or manifest["training_performed"]
        or manifest["test_accessed"]
    ):
        raise ValueError(f"Feature lineage mismatch: {episode}")
    required = {
        "distances.npy",
        "embeddings.npy",
        "prototypes.safetensors",
        "labels.json",
        "event_ids.json",
    }
    if set(manifest["artifact_sha256"]) != required:
        raise ValueError("Incomplete feature manifest")
    for name, expected in manifest["artifact_sha256"].items():
        if sha256_file(features / name) != expected:
            raise ValueError(f"Feature hash mismatch: {episode}/{name}")
    labels = json.loads((features / "labels.json").read_text())
    if labels != [l for l in plan["labels"] if l in plan["counts"][episode]["prototype"]]:
        raise ValueError("Prototype label order mismatch")
    if json.loads((features / "event_ids.json").read_text()) != ids:
        raise ValueError("Feature row alignment mismatch")
    matrix = np.load(features / "distances.npy", allow_pickle=False)
    if matrix.shape != (len(ids), len(labels)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid distance matrix")
    return matrix, labels


def measure(matrix, labels, truth, calibration, hidden, plan):
    target = np.asarray([r["original_label"] for r in truth])
    pseudo = np.isin(target, hidden)
    oos = target == "oos"
    known = ~(pseudo | oos)
    audit = ~calibration
    scores = matrix.min(axis=1).astype(float)
    known_scores = scores[known & calibration]
    alpha, confidence = (plan["config"][k] for k in ["known_false_positive_budget", "confidence"])
    tolerance, rank = tolerance_threshold(known_scores, alpha, confidence)
    nearest = np.asarray(labels)[matrix.argmin(axis=1)]
    result = {
        "calibration_known_n": len(known_scores),
        "tolerance_rank": rank,
        "bank_size": len(labels),
        "methods": {},
    }
    for method, threshold in [
        ("current_quantile_3pct", budget_threshold(known_scores, alpha)),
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
            metrics["known"]["flagged"], metrics["known"]["n"], confidence
        )
        predicted = np.where(flagged, "oos", nearest)
        for group in ["old", "new"]:
            kept = [l for l in plan[f"{group}_labels"] if l not in hidden]
            mask = audit & np.isin(target, kept)
            metrics[f"prototype_{group}_macro_f1"] = (
                f1_score(
                    target[mask], predicted[mask], labels=kept, average="macro", zero_division=0
                )
                if kept
                else None
            )
        result["methods"][method] = metrics
    for group, positive in [("pseudo", pseudo), ("true_oos", oos)]:
        mask = audit & (known | positive)
        result[f"{group}_vs_known_auroc"] = roc_auc_score(positive[mask], scores[mask])
    return result


def analyze(destination=DEFAULT, output=None):
    if (destination / "results.json").exists():
        raise ValueError("Preserve existing results")
    plan = verify_lock(destination)
    output = output or destination / "download/intent_exclusion"
    complete = json.loads((output / "complete.json").read_text())
    lock_hash = sha256_file(destination / "lock.json")
    if complete != {"lock_sha256": lock_hash, "episodes": plan["episode_names"]}:
        raise ValueError("Incomplete or mismatched suite")
    execution = json.loads((output / "execution.json").read_text())
    if execution["script_sha256"] != sha256_file(destination / "job/run.py"):
        raise ValueError("Executed worker differs from prepared job")
    truth = load_rows(destination / "audit_rows.jsonl")
    ids = [row_id(r) for r in truth]
    calibration = np.isin(ids, plan["calibration_ids"])
    full, labels = load_features(output, destination, plan, "full_control", ids)
    results = []
    for i, hidden in enumerate(plan["folds"]):
        cold, cold_labels = load_features(output, destination, plan, f"fold_{i + 1}", ids)
        keep = [j for j, label in enumerate(labels) if label not in hidden]
        masked_labels = [labels[j] for j in keep]
        if cold_labels != masked_labels:
            raise ValueError("Paired bank labels differ")
        arms = {
            "exposed_full_bank": measure(full, labels, truth, calibration, hidden, plan),
            "exposed_masked_bank": measure(
                full[:, keep], masked_labels, truth, calibration, hidden, plan
            ),
            "excluded_retained_bank": measure(cold, cold_labels, truth, calibration, hidden, plan),
        }
        deltas = {}
        for name, left, right in [
            ("prototype_removal", "exposed_full_bank", "exposed_masked_bank"),
            ("adapter_exclusion", "exposed_masked_bank", "excluded_retained_bank"),
        ]:
            deltas[name] = {
                method: {
                    "pseudo_recall": arms[right]["methods"][method]["pseudo"]["rate"]
                    - arms[left]["methods"][method]["pseudo"]["rate"],
                    "known_fpr": arms[right]["methods"][method]["known"]["rate"]
                    - arms[left]["methods"][method]["known"]["rate"],
                    "ood_f1": arms[right]["methods"][method]["ood_f1"]
                    - arms[left]["methods"][method]["ood_f1"],
                }
                for method in plan["config"]["methods"]
            }
        results.append({"fold": i + 1, "hidden_intents": hidden, "arms": arms, "deltas": deltas})
    report = {
        "mode": "fresh_adapter_intent_exclusion_development",
        "promotion_eligible": False,
        "lock_sha256": lock_hash,
        "additional_labels": 0,
        "test_accessed": False,
        "results": results,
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
            json.dumps(
                {
                    "prepared": str(args.experiment_dir),
                    "episodes": {
                        name: {stage: sum(counts.values()) for stage, counts in stages.items()}
                        for name, stages in plan["counts"].items()
                    },
                },
                indent=2,
            )
        )
    elif args.action == "verify":
        verify_lock(args.experiment_dir)
        print("Lock, sources and rendered job verified")
    else:
        print(json.dumps(analyze(args.experiment_dir, args.output), indent=2))


if __name__ == "__main__":
    main()
