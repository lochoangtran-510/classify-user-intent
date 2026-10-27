"""Prepare immutable paired masked-CE / SupCon development jobs from cold V0."""

import argparse
import base64
import hashlib
import json
import zlib
from datetime import UTC, datetime
from pathlib import Path

import yaml

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.contrastive_objective import paired_epoch_order
from intent_mlops.retraining.intent_exclusion import expand_payload, row_id, validate_episode
from pipelines.run_frozen_detector import DEFAULT as FROZEN_DETECTOR
from pipelines.run_frozen_detector import verify_lock as verify_frozen_detector
from pipelines.run_intent_exclusion import DEFAULT as PARENT
from pipelines.run_intent_exclusion import load_features, load_rows
from pipelines.run_intent_exclusion import verify_lock as verify_parent

DEFAULT = ROOT / "runtime/experiments/contrastive-stage1-development-v1"
CONFIG = ROOT / "configs/contrastive_stage1_development.yaml"
WORKER = ROOT / "kaggle/contrastive_stage1/run.py"
EPISODE_HELPER = ROOT / "src/intent_mlops/retraining/intent_exclusion.py"
OBJECTIVE_HELPER = ROOT / "src/intent_mlops/retraining/contrastive_objective.py"
ANALYZER = ROOT / "pipelines/analyze_contrastive_stage1.py"
PARENT_OUTPUT = PARENT / "download/intent_exclusion"
PARENT_KERNEL = "trnhongxunlc/intent-exclusion-dev-20261007"
ARMS = ["masked_ce", "masked_ce_supcon"]


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def validate_configuration(config, parent):
    """Keep the authorized comparison fixed before any new model is trained."""
    previous = parent["config"]
    for key in ["model", "qlora", "seed", "known_false_positive_budget", "confidence"]:
        if config[key] != previous[key]:
            raise ValueError(f"Configuration differs from cold parent: {key}")
    training = {key: value for key, value in previous["training"].items() if key != "stage0_epochs"}
    training.update(per_device_batch_size=4, gradient_scaler_init_scale=1024.0)
    if config["training"] != training:
        raise ValueError("Keep fixed V1 epochs, effective batch size and optimization settings")
    if (
        config["arms"] != ARMS
        or config["folds"] != 5
        or config["checkpoint_selection"] != "fixed_final_epoch_no_validation"
        or config["promotion_eligible"] is not False
        or config["test_access"] is not False
        or config["valid_pair_requires_zero_skipped_updates"] is not True
    ):
        raise ValueError("Invalid paired development or checkpoint policy")
    if config["contrastive"] != {
        "weight": 0.1,
        "temperature": 0.1,
        "views": 2,
        "sampling": "same_intent_pairs_exactly_once_per_epoch",
        "known_only": True,
        "prompt": "stage0",
        "pooling": "last_prompt_token",
    }:
        raise ValueError("Contrastive objective differs from the fixed comparison")
    if (
        config["primary_score"] != "prototype_cosine"
        or config["primary_calibration"] != "tolerance_95pct"
        or config["diagnostic_calibration"] != "current_quantile_3pct"
    ):
        raise ValueError("Keep prototype score and the predeclared calibration methods")
    if (
        config.get("prototype_math_max_abs") != 0.00025
        or config.get("distance_math_max_abs") != 0.000003
    ):
        raise ValueError("Keep the fixed prototype/distance numerical consistency limits")
    if config["screening"] != {
        "known_fpr_upper_all_folds_below": 0.03,
        "pseudo_total_strictly_above_matched_ce": True,
        "pseudo_total_strictly_above_frozen_tolerance": 641,
        "ood_f1_each_fold_at_least_matched_ce": True,
        "generated_old_new_f1_each_fold_at_least_matched_ce": True,
        "confirmation_before_promotion": True,
        "stretch_pseudo_detected_total_exceeds": 745,
    }:
        raise ValueError("Screening differs from the predeclared paired comparison")


def parent_lineage(parent):
    complete_path = PARENT_OUTPUT / "complete.json"
    if json.loads(complete_path.read_text()) != {
        "lock_sha256": sha256_file(PARENT / "lock.json"),
        "episodes": parent["episode_names"],
    }:
        raise ValueError("Incomplete cold parent suite")
    if json.loads((PARENT_OUTPUT / "execution.json").read_text())["script_sha256"] != sha256_file(
        PARENT / "job/run.py"
    ):
        raise ValueError("Cold parent worker lineage mismatch")
    if json.loads((PARENT / "results.json").read_text())["lock_sha256"] != sha256_file(
        PARENT / "lock.json"
    ):
        raise ValueError("Cold parent results lineage mismatch")
    verify_frozen_detector(FROZEN_DETECTOR)
    frozen = json.loads((FROZEN_DETECTOR / "results.json").read_text())
    if (
        frozen["lock_sha256"] != sha256_file(FROZEN_DETECTOR / "lock.json")
        or frozen["aggregate"]["prototype_cosine"]["tolerance_95pct"]["pseudo_detected"] != 641
    ):
        raise ValueError("Frozen prototype tolerance baseline changed")
    return {
        "parent_lock_sha256": sha256_file(PARENT / "lock.json"),
        "parent_results_sha256": sha256_file(PARENT / "results.json"),
        "parent_complete_sha256": sha256_file(complete_path),
        "parent_execution_sha256": sha256_file(PARENT_OUTPUT / "execution.json"),
        "parent_audit_sha256": sha256_file(PARENT / "audit_rows.jsonl"),
        "frozen_detector_lock_sha256": sha256_file(FROZEN_DETECTOR / "lock.json"),
        "frozen_detector_results_sha256": sha256_file(FROZEN_DETECTOR / "results.json"),
    }


def prepare(destination=DEFAULT, owner="trnhongxunlc", slug="contrastive-stage1-dev-20261009"):
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Preserve existing experiment; never overwrite a lock")
    parent = verify_parent(PARENT)
    config = yaml.safe_load(CONFIG.read_text())
    validate_configuration(config, parent)
    lineage = parent_lineage(parent)
    shared = json.loads((PARENT / "payload.json").read_text())
    shared["episodes"] = [e for e in shared["episodes"] if e["name"] != "full_control"]
    data = expand_payload(shared)
    episodes = data["episodes"]
    names = [e["name"] for e in episodes]
    if names != [f"fold_{i}" for i in range(1, 6)]:
        raise ValueError("Exactly five locked cold-intent folds are required")
    if any(set(row) != {"source_sample_id", "text"} for row in data["evaluation"]):
        raise ValueError("Evaluation payload must contain IDs and utterances only")
    ids = [row_id(row) for row in load_rows(PARENT / "audit_rows.jsonl")]
    if [row_id(row) for row in data["evaluation"]] != ids:
        raise ValueError("Evaluation ID order differs from the parent audit")
    parent_files, counts, sampler_hashes = {}, {}, {}
    for episode in episodes:
        name = episode["name"]
        counts[name] = validate_episode(episode, data["evaluation"])
        if counts[name] != parent["counts"][name]:
            raise ValueError(f"Episode training/prototype corpus changed: {name}")
        # This verifies both original phases and the feature lineage, including
        # the exact cold V0 that initializes both newly trained V1 arms.
        load_features(PARENT_OUTPUT, PARENT, parent, name, ids)
        root = PARENT_OUTPUT / name
        paths = sorted(
            p
            for p in (root / "stage0").iterdir()
            if p.is_file() and p.name not in {"training_args.bin", "README.md"}
        )
        parent_files[name] = {str(p.relative_to(root)): sha256_file(p) for p in paths}
        required = {
            "stage0/adapter_model.safetensors",
            "stage0/adapter_config.json",
            "stage0/training_manifest.json",
            "stage0/tokenizer.json",
            "stage0/tokenizer_config.json",
        }
        if not required <= parent_files[name].keys():
            raise ValueError(f"Incomplete cold V0 adapter/tokenizer: {name}")
        stage_ids = [row_id(row) for row in episode["stage1"]]
        stage_labels = [row["label"] for row in episode["stage1"]]
        sampler_hashes[name] = []
        for epoch in range(config["training"]["stage1_epochs"]):
            order = paired_epoch_order(stage_labels, config["seed"], epoch)
            if sorted(order) != list(range(len(stage_ids))):
                raise ValueError("Sampler must expose each retained training row exactly once")
            sampler_hashes[name].append(
                hashlib.sha256(json.dumps([stage_ids[i] for i in order]).encode()).hexdigest()
            )
    raw = json.dumps(shared, ensure_ascii=False, sort_keys=True).encode()
    plan = {
        **config,
        **lineage,
        "config": config,
        "episodes": names,
        "episode_counts": counts,
        "parent_files": parent_files,
        "parent_kernel": PARENT_KERNEL,
        "sampler_epoch_sha256": sampler_hashes,
        "labels": parent["labels"],
        "old_labels": parent["old_labels"],
        "new_labels": parent["new_labels"],
        "calibration_ids": parent["calibration_ids"],
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
        "comparison": "matched V1 masked CE versus masked CE plus 0.1 SupCon from each cold V0",
        "frozen_tolerance_pseudo_detected": 641,
        "limitations": [
            "reused development calibration/audit; no independent confirmation or promotion",
            "excluded from benchmark fine-tuning does not imply absent foundation pretraining",
            "one seed and fixed contrastive weight/temperature; no audit-based sweep",
            "paired minibatches differ from historical V1; only the matched rerun isolates loss",
            "two stochastic prompt views and their backward paths are computed in both arms",
            "same-row dropout positives remain; distinct-row/negative support is reported",
            "each fold has its own cold V0; retained known and OOS audit rows repeat across folds",
            "FP16 skipped optimizer updates make the paired screening inconclusive",
            "raw and detector-gated generated-label F1 are measured after fixed training",
            "all existing replay, serving detector, champion and promotion gate remain fixed",
        ],
    }
    sources = [
        CONFIG,
        WORKER,
        Path(__file__).resolve(),
        ANALYZER,
        OBJECTIVE_HELPER,
        EPISODE_HELPER,
        ROOT / "pipelines/run_intent_exclusion.py",
        ROOT / "pipelines/run_frozen_detector.py",
        ROOT / "src/intent_mlops/retraining/frozen_detector.py",
        ROOT / "src/intent_mlops/retraining/pseudo_unknown.py",
        ROOT / "src/intent_mlops/retraining/tolerance_calibration.py",
        ROOT / "src/intent_mlops/evaluation/promotion.py",
        PARENT / "results.json",
        FROZEN_DETECTOR / "lock.json",
        FROZEN_DETECTOR / "results.json",
    ]
    plan_text = json_text(plan)
    lock = {
        "locked_at": datetime.now(UTC).isoformat(),
        "mode": "paired_stage1_masked_ce_supcon_development",
        "promotion_eligible": False,
        "test_accessed": False,
        "additional_labels": 0,
        "planned_training_phases": len(names) * len(ARMS),
        "stage0_training_performed": False,
        "checkpoint_selection": config["checkpoint_selection"],
        "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
        "artifact_sha256": {
            "payload.json": plan["payload_sha256"],
            "plan.json": hashlib.sha256(plan_text.encode()).hexdigest(),
        },
    }
    lock_text = json_text(lock)
    lock_hash = hashlib.sha256(lock_text.encode()).hexdigest()
    job_config = {
        **config,
        "episodes": names,
        "parent_files": parent_files,
        "parent_lock_sha256": lineage["parent_lock_sha256"],
        "parent_complete_sha256": lineage["parent_complete_sha256"],
        "payload_sha256": plan["payload_sha256"],
        "lock_sha256": lock_hash,
        "payload": base64.b64encode(zlib.compress(raw)).decode(),
    }
    rendered = WORKER.read_text().replace(
        "__EPISODE_VALIDATION_SOURCE__", repr(EPISODE_HELPER.read_text())
    )
    rendered = rendered.replace(
        "__CONTRASTIVE_OBJECTIVE_SOURCE__", repr(OBJECTIVE_HELPER.read_text())
    )
    rendered = rendered.replace(
        "__CONTRASTIVE_STAGE1_CONFIG__", json.dumps(job_config, sort_keys=True)
    )
    compile(rendered, "run.py", "exec")
    if len(rendered.encode()) >= 1_000_000:
        raise ValueError("Rendered Kaggle source must be smaller than 1 MB")
    metadata = {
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
    }
    metadata_text = json_text(metadata)
    job_manifest = {
        "lock_sha256": lock_hash,
        "artifact_sha256": {
            "run.py": hashlib.sha256(rendered.encode()).hexdigest(),
            "kernel-metadata.json": hashlib.sha256(metadata_text.encode()).hexdigest(),
        },
    }
    # Every validation, source read and rendering check precedes filesystem mutation.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "payload.json").write_bytes(raw)
    (destination / "plan.json").write_text(plan_text)
    (destination / "lock.json").write_text(lock_text)
    job = destination / "job"
    job.mkdir()
    (job / "run.py").write_text(rendered)
    (job / "kernel-metadata.json").write_text(metadata_text)
    (destination / "job_manifest.json").write_text(json_text(job_manifest))
    return plan


def verify_lock(destination=DEFAULT):
    destination = Path(destination)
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
    validate_configuration(plan["config"], parent)
    lineage = parent_lineage(parent)
    if any(plan[key] != sha for key, sha in lineage.items()):
        raise ValueError("Parent or frozen baseline changed after lock")
    for name, files in plan["parent_files"].items():
        for relative, sha in files.items():
            if (
                not relative.startswith("stage0/")
                or sha256_file(PARENT_OUTPUT / name / relative) != sha
            ):
                raise ValueError(f"Cold V0 parent artifact changed: {name}/{relative}")
    return plan, parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "analyze"])
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        plan = prepare(args.experiment_dir)
        print(json.dumps({"prepared": str(args.experiment_dir), "counts": plan["episode_counts"]}))
    elif args.action == "verify":
        verify_lock(args.experiment_dir)
        print("Paired Stage-1 lock, cold V0 parents and frozen baseline verified")
    else:
        from pipelines.analyze_contrastive_stage1 import analyze

        result = analyze(args.experiment_dir, args.output)
        print(json.dumps({k: result[k] for k in ["aggregate", "primary_screening"]}, indent=2))


if __name__ == "__main__":
    main()
