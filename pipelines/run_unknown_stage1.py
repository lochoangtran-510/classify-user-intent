"""Prepare an immutable private Kaggle comparison of candidate-set CE and unknown CE."""

import argparse
import base64
import hashlib
import json
import zlib
from datetime import UTC, datetime
from pathlib import Path

import yaml
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.contrastive_objective import paired_epoch_order
from intent_mlops.retraining.intent_exclusion import expand_payload, row_id, validate_episode
from intent_mlops.retraining.unknown_objective import (
    UNKNOWN_ARMS,
    candidate_messages,
    encode_completion,
    encode_training_epoch,
    stable_hash,
)
from pipelines.run_contrastive_stage1 import DEFAULT as SOURCE
from pipelines.run_contrastive_stage1 import PARENT, PARENT_KERNEL, PARENT_OUTPUT, json_text
from pipelines.run_contrastive_stage1 import verify_lock as verify_source

DEFAULT = ROOT / "runtime/experiments/unknown-stage1-development-v1"
CONFIG = ROOT / "configs/unknown_stage1_development.yaml"
WORKER = ROOT / "kaggle/unknown_stage1/run.py"
EPISODE_HELPER = ROOT / "src/intent_mlops/retraining/intent_exclusion.py"
OBJECTIVE_HELPER = ROOT / "src/intent_mlops/retraining/contrastive_objective.py"
UNKNOWN_HELPER = ROOT / "src/intent_mlops/retraining/unknown_objective.py"


class LocalTokenizer:
    """Offline tokenizer.json/chat-template preflight; worker checks exact token hashes."""

    def __init__(self, directory):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.template = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True
        ).from_string((directory / "chat_template.jinja").read_text())
        config = json.loads((directory / "tokenizer_config.json").read_text())
        eos = config["eos_token"]
        if not isinstance(eos, str):
            eos = eos["content"]
        self.eos_token_id = self.tokenizer.token_to_id(eos)
        if self.eos_token_id is None:
            raise ValueError("Unknown EOS token")

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        rendered = self.template.render(
            messages=messages, tools=None, add_generation_prompt=add_generation_prompt
        )
        return (
            self.tokenizer.encode(rendered, add_special_tokens=False).ids if tokenize else rendered
        )


def validate_configuration(config, source):
    previous = source["config"]
    for key in ["model", "qlora", "seed", "known_false_positive_budget", "confidence"]:
        if config[key] != previous[key]:
            raise ValueError(f"Keep pinned cold setup: {key}")
    expected_training = {**previous["training"], "per_device_batch_size": 2}
    if config["training"] != expected_training:
        raise ValueError("Keep matched fixed V1 optimization and two-row microbatches")
    if (
        config["arms"] != UNKNOWN_ARMS
        or config["folds"] != 5
        or config["candidate_max_length"] != 1024
        or config["promotion_eligible"] is not False
        or config["test_access"] is not False
        or config["checkpoint_selection"] != "fixed_final_epoch_no_validation"
        or config["valid_pair_requires_zero_skipped_updates"] is not True
        or config["primary_arm"] != "candidate_unknown"
        or config["primary_score"] != "unknown_margin"
        or config["comparator_arm"] != "candidate_ce"
        or config["comparator_score"] != "prototype_cosine"
        or config["primary_calibration"] != "tolerance_95pct"
        or config["diagnostic_calibration"] != "current_quantile_3pct"
        or config["prototype_math_max_abs"] != 0.00025
        or config["distance_math_max_abs"] != 0.000003
    ):
        raise ValueError("Invalid fixed unknown development protocol")
    if config["unknown"] != {
        "token": "oos",
        "schedule": "per_class_rank_plus_epoch_mod4",
        "full_set_phases": [0, 1],
        "subset_phases": [2, 3],
        "excluded_phase": 3,
        "subset_size": "floor_half_retained_known",
        "ce_reduction": "mean_of_per_row_completion_token_means",
        "inference_candidates": "all_retained_known_in_locked_order",
        "novelty_score": "mean_logp_oos_minus_mean_logp_greedy_known_including_eos",
    }:
        raise ValueError("Unknown objective differs from the fixed comparison")
    if config["generation"] != {"batch_size": 4, "max_new_tokens": 32, "do_sample": False} or (
        config["score_batch_size"] != 2
    ):
        raise ValueError("Inference configuration differs")
    if config["screening"] != {
        "known_fpr_upper_all_folds_below": 0.03,
        "pseudo_total_strictly_above_matched_ce_cosine": True,
        "ood_f1_each_fold_at_least_matched_ce_cosine": True,
        "generated_old_new_f1_each_fold_at_least_matched_ce_cosine": True,
        "confirmation_before_promotion": True,
    }:
        raise ValueError("Screening policy differs")


def prepare(destination=DEFAULT, owner="trnhongxunlc", slug="unknown-stage1-dev-20261021"):
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Preserve existing experiment; never overwrite a lock")
    source, parent = verify_source(SOURCE)
    config = yaml.safe_load(CONFIG.read_text())
    validate_configuration(config, source)
    shared = json.loads((SOURCE / "payload.json").read_text())
    data = expand_payload(shared)
    names = [e["name"] for e in data["episodes"]]
    if names != [f"fold_{i}" for i in range(1, 6)]:
        raise ValueError("Require five cold folds")
    if any(set(r) != {"source_sample_id", "text"} for r in data["evaluation"]):
        raise ValueError("Evaluation targets must not be sent to Kaggle")
    training_preflight, evaluation_preflight, counts, orders = {}, {}, {}, {}
    for episode in data["episodes"]:
        name = episode["name"]
        print(f"Checking candidate prompts and all training tokens: {name}", flush=True)
        counts[name] = validate_episode(episode, data["evaluation"])
        if counts[name] != source["episode_counts"][name]:
            raise ValueError("Training/prototype corpus differs from cold source")
        tokenizer = LocalTokenizer(PARENT_OUTPUT / name / "stage0")
        training_preflight[name] = {}
        for arm in config["arms"]:
            training_preflight[name][arm] = [
                encode_training_epoch(
                    episode["stage1"],
                    episode["labels"],
                    arm,
                    config["seed"],
                    epoch,
                    tokenizer,
                    config["candidate_max_length"],
                )[1]
                for epoch in range(config["training"]["stage1_epochs"])
            ]
        orders[name] = []
        for epoch in range(config["training"]["stage1_epochs"]):
            order = paired_epoch_order(
                [r["label"] for r in episode["stage1"]], config["seed"], epoch
            )
            if sorted(order) != list(range(len(episode["stage1"]))):
                raise ValueError("Sampler duplicates or omits training rows")
            orders[name].append(
                hashlib.sha256(
                    json.dumps([row_id(episode["stage1"][i]) for i in order]).encode()
                ).hexdigest()
            )
        prompts = [
            tokenizer.apply_chat_template(
                candidate_messages(r["text"], episode["labels"]),
                tokenize=True,
                add_generation_prompt=True,
            )
            for r in data["evaluation"]
        ]
        max_length = max(map(len, prompts))
        if max_length + config["generation"]["max_new_tokens"] > config["candidate_max_length"]:
            raise ValueError("Evaluation prompt plus completion would be truncated")
        suffixes = [
            encode_completion(
                tokenizer,
                candidate_messages("x", episode["labels"]),
                label,
                config["candidate_max_length"],
            )[2]
            for label in [*episode["labels"], "oos"]
        ]
        if max(map(len, suffixes)) > config["generation"]["max_new_tokens"]:
            raise ValueError("Label exceeds generation cap")
        evaluation_preflight[name] = {
            "prompt_ids_sha256": stable_hash(prompts),
            "rows": len(prompts),
            "max_prompt_tokens": max_length,
            "sum_prompt_tokens": sum(map(len, prompts)),
            "max_completion_tokens": max(map(len, suffixes)),
        }
    raw = json.dumps(shared, ensure_ascii=False, sort_keys=True).encode()
    plan = {
        **config,
        "config": config,
        "episodes": names,
        "episode_counts": counts,
        "parent_files": source["parent_files"],
        "parent_kernel": PARENT_KERNEL,
        "parent_lock_sha256": source["parent_lock_sha256"],
        "parent_complete_sha256": source["parent_complete_sha256"],
        "parent_audit_sha256": source["parent_audit_sha256"],
        "source_ce_lock_sha256": sha256_file(SOURCE / "lock.json"),
        "source_ce_payload_sha256": sha256_file(SOURCE / "payload.json"),
        "training_preflight": training_preflight,
        "evaluation_preflight": evaluation_preflight,
        "sampler_epoch_sha256": orders,
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
        "labels": parent["labels"],
        "old_labels": parent["old_labels"],
        "new_labels": parent["new_labels"],
        "calibration_ids": parent["calibration_ids"],
        "limitations": [
            "development on reused audit; one seed; no independent confirmation or promotion",
            "known and true OOS rows repeat across folds; do not pool them as independent samples",
            "subset-conditioned unknown component only, not a full UnLLM reproduction",
            "both arms change prompts, CE reduction and microbatch from historical CE",
            "equal row exposures and updates, but token lengths differ and are reported",
            "unknown targets from retained known subsets are not unseen-intent training examples",
            "full-candidate inference differs from subset contexts; transfer must be measured",
            "primary compares the treatment/score bundle; same-score comparisons isolate training",
            "known candidate is greedy, not the globally most likely label sequence",
            "length-normalized completion likelihood is a score, not a calibrated probability",
            "two extra seeds and independent confirmation are not authorized by this job",
        ],
    }
    sources = [
        CONFIG,
        WORKER,
        Path(__file__).resolve(),
        EPISODE_HELPER,
        OBJECTIVE_HELPER,
        UNKNOWN_HELPER,
        ROOT / "pipelines/analyze_unknown_stage1.py",
        ROOT / "docs/unknown-stage1-protocol.md",
        ROOT / "tests/test_unknown_stage1.py",
        ROOT / "pipelines/analyze_contrastive_stage1.py",
        ROOT / "pipelines/run_contrastive_stage1.py",
        ROOT / "pipelines/run_frozen_detector.py",
        ROOT / "pipelines/run_intent_exclusion.py",
        ROOT / "src/intent_mlops/retraining/frozen_detector.py",
        ROOT / "src/intent_mlops/retraining/tolerance_calibration.py",
        ROOT / "src/intent_mlops/retraining/pseudo_unknown.py",
        ROOT / "src/intent_mlops/evaluation/promotion.py",
    ]
    plan_text = json_text(plan)
    lock = {
        "locked_at": datetime.now(UTC).isoformat(),
        "mode": "candidate_unknown_stage1_development",
        "promotion_eligible": False,
        "test_accessed": False,
        "additional_labels": 0,
        "planned_training_phases": 10,
        "stage0_training_performed": False,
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
        **{
            key: plan[key]
            for key in [
                "episodes",
                "parent_files",
                "parent_lock_sha256",
                "parent_complete_sha256",
                "payload_sha256",
                "training_preflight",
                "evaluation_preflight",
                "sampler_epoch_sha256",
            ]
        },
        "lock_sha256": lock_hash,
        "payload": base64.b64encode(zlib.compress(raw)).decode(),
    }
    rendered = WORKER.read_text()
    for marker, path in [
        ("__EPISODE_VALIDATION_SOURCE__", EPISODE_HELPER),
        ("__CONTRASTIVE_OBJECTIVE_SOURCE__", OBJECTIVE_HELPER),
        ("__UNKNOWN_OBJECTIVE_SOURCE__", UNKNOWN_HELPER),
    ]:
        rendered = rendered.replace(marker, repr(path.read_text()))
    rendered = rendered.replace("__UNKNOWN_STAGE1_CONFIG__", json.dumps(job_config, sort_keys=True))
    compile(rendered, "run.py", "exec")
    if len(rendered.encode()) >= 1_000_000:
        raise ValueError("Kaggle source exceeds 1 MB")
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
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "payload.json").write_bytes(raw)
    (destination / "plan.json").write_text(plan_text)
    (destination / "lock.json").write_text(lock_text)
    (destination / "job").mkdir()
    (destination / "job/run.py").write_text(rendered)
    (destination / "job/kernel-metadata.json").write_text(metadata_text)
    (destination / "job_manifest.json").write_text(json_text(job_manifest))
    return plan


def verify_lock(destination=DEFAULT):
    destination = Path(destination)
    source, parent = verify_source(SOURCE)
    lock = json.loads((destination / "lock.json").read_text())
    for key, root in [("source_sha256", ROOT), ("artifact_sha256", destination)]:
        for name, sha in lock[key].items():
            if sha256_file(root / name) != sha:
                raise ValueError(f"Locked {key} changed: {name}")
    plan = json.loads((destination / "plan.json").read_text())
    validate_configuration(plan["config"], source)
    if (
        plan["source_ce_lock_sha256"] != sha256_file(SOURCE / "lock.json")
        or plan["source_ce_payload_sha256"] != sha256_file(SOURCE / "payload.json")
        or plan["parent_audit_sha256"] != sha256_file(PARENT / "audit_rows.jsonl")
        or plan["parent_files"] != source["parent_files"]
        or plan["parent_lock_sha256"] != source["parent_lock_sha256"]
        or plan["parent_complete_sha256"] != source["parent_complete_sha256"]
    ):
        raise ValueError("Parent lineage changed")
    job = json.loads((destination / "job_manifest.json").read_text())
    if job["lock_sha256"] != sha256_file(destination / "lock.json"):
        raise ValueError("Job lock mismatch")
    for name, sha in job["artifact_sha256"].items():
        if sha256_file(destination / "job" / name) != sha:
            raise ValueError(f"Job changed after lock: {name}")
    return plan, parent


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
                    "episodes": plan["episodes"],
                    "evaluation_preflight": plan["evaluation_preflight"],
                },
                indent=2,
            )
        )
    elif args.action == "verify":
        verify_lock(args.experiment_dir)
        print("Unknown-stage1 lock, tokenizer preflight and cold V0 lineage verified")
    else:
        from pipelines.analyze_unknown_stage1 import analyze

        report = analyze(args.experiment_dir, args.output)
        print(json.dumps({k: report[k] for k in ["aggregate", "primary_screening"]}, indent=2))


if __name__ == "__main__":
    main()
