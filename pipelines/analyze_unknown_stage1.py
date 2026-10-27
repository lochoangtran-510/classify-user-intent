"""Validate all ten unknown-aware arms and evaluate predeclared two-by-two contrasts."""

import json
import math

import numpy as np

from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.frozen_detector import unit_matrix
from intent_mlops.retraining.intent_exclusion import expand_payload, row_id, validate_episode
from pipelines.analyze_contrastive_stage1 import measure_candidate, read_prototypes, require_fields
from pipelines.run_intent_exclusion import load_rows, write_json


def validate_training(root, name, arm, plan, episode, lock_hash):
    config, hyper = plan["config"], plan["config"]["training"]
    manifest = json.loads((root / "adapter/training_manifest.json").read_text())
    n = len(episode["stage1"])
    epochs = hyper["stage1_epochs"]
    steps = math.ceil(n / hyper["target_effective_batch_size"]) * epochs
    micro = math.ceil(n / hyper["per_device_batch_size"]) * epochs
    require_fields(
        manifest,
        {
            "episode": name,
            "arm": arm,
            "stage": "stage1",
            "lock_sha256": lock_hash,
            "payload_sha256": plan["payload_sha256"],
            "parent_lock_sha256": plan["parent_lock_sha256"],
            "parent_adapter_sha256": plan["parent_files"][name]["stage0/adapter_model.safetensors"],
            "parent_files": plan["parent_files"][name],
            "adapter_sha256": sha256_file(root / "adapter/adapter_model.safetensors"),
            "adapter_config_sha256": sha256_file(root / "adapter/adapter_config.json"),
            "initialization": "own_cold_episode_stage0",
            "base_revision": config["model"]["revision"],
            "checkpoint_selection": "fixed_final_epoch_no_validation",
            "validation_accessed": False,
            "validation_selection_performed": False,
            "test_accessed": False,
            "hidden_intents": episode["hidden_intents"],
            "counts": plan["episode_counts"][name]["stage1"],
            "training_hyperparameters": hyper,
            "seed": config["seed"],
            "qlora": config["qlora"],
            "optimizer_steps": steps,
            "optimizer_step_attempts": steps,
            "microbatches": micro,
            "world_size": 1,
            "per_device_batch_size": hyper["per_device_batch_size"],
            "gradient_accumulation_steps": hyper["target_effective_batch_size"]
            // hyper["per_device_batch_size"],
            "effective_batch_size": hyper["target_effective_batch_size"],
            "final_epoch": epochs,
            "completion_only_mask": True,
            "prompt_and_padding_targets": -100,
            "ce_reduction": config["unknown"]["ce_reduction"],
            "unknown_config": config["unknown"],
            "candidate_max_length": config["candidate_max_length"],
            "training_token_audit": plan["training_preflight"][name][arm],
            "sampler_epoch_sha256": plan["sampler_epoch_sha256"][name],
            "sampler_order_observed_and_verified": True,
            "observed_training_row_count": n * epochs,
            "auxiliary_forward_calls_per_microbatch": 0,
            "contrastive_weight": 0.0,
            "gradient_scaler_init_scale": hyper["gradient_scaler_init_scale"],
        },
        f"Training lineage mismatch {name}/{arm}",
    )
    skipped = manifest["skipped_optimizer_steps"]
    if (
        type(skipped) is not int
        or not 0 <= skipped <= steps
        or manifest["realized_optimizer_steps"] != steps - skipped
    ):
        raise ValueError("Invalid realized optimizer updates")
    trace = manifest["optimizer_step_trace"]
    if len(trace) != steps or sum(bool(r["skipped"]) for r in trace) != skipped:
        raise ValueError("Optimizer trace mismatch")
    for i, row in enumerate(trace, 1):
        if (
            row["attempt"] != i
            or type(row["skipped"]) is not bool
            or not math.isfinite(row["scale_after_attempt"])
            or row["scale_after_attempt"] <= 0
        ):
            raise ValueError("Invalid optimizer trace")
    if (
        not math.isfinite(manifest["gradient_scaler_final_scale"])
        or manifest["gradient_scaler_final_scale"] <= 0
    ):
        raise ValueError("Invalid gradient scaler")
    loss = manifest["loss_sums"]
    if (
        loss["microbatches"] != micro
        or not math.isfinite(loss["row_mean_completion_ce"])
        or loss["row_mean_completion_ce"] < 0
    ):
        raise ValueError("Invalid loss accounting")
    return manifest


def validate_features(root, name, arm, plan, episode, ids, train, lock_hash):
    features = root / "features"
    manifest = json.loads((features / "manifest.json").read_text())
    require_fields(
        manifest,
        {
            "episode": name,
            "arm": arm,
            "lock_sha256": lock_hash,
            "payload_sha256": plan["payload_sha256"],
            "adapter_sha256": train["adapter_sha256"],
            "prototype_counts": plan["episode_counts"][name]["prototype"],
            "prototype_source": "episode_finetune_rows_only",
            "pooling": "last_prompt_token",
            "system_prompt": "stage0",
            "test_accessed": False,
            "training_performed": False,
            "audit_labels_accessed": False,
        },
        f"Feature lineage mismatch {name}/{arm}",
    )
    parity = manifest["transformer_only_forward_parity_max_abs"]
    if not math.isfinite(parity) or not 0 <= parity <= 1e-6:
        raise ValueError("Detector-forward parity mismatch")
    names = {
        "distances.npy",
        "embeddings.npy",
        "prototypes.safetensors",
        "labels.json",
        "event_ids.json",
        "generated_predictions.jsonl",
        "reference_embeddings.npy",
        "reference_ids.json",
        "reference_labels.json",
        "known_logp.npy",
        "unknown_logp.npy",
        "unknown_margin.npy",
    }
    if set(manifest["artifact_sha256"]) != names:
        raise ValueError("Incomplete candidate feature manifest")
    for file, sha in manifest["artifact_sha256"].items():
        if sha256_file(features / file) != sha:
            raise ValueError(f"Feature artifact changed {name}/{arm}/{file}")
    labels = json.loads((features / "labels.json").read_text())
    if labels != episode["labels"] or json.loads((features / "event_ids.json").read_text()) != ids:
        raise ValueError("Candidate label or evaluation ID alignment mismatch")
    query = unit_matrix(np.load(features / "embeddings.npy", allow_pickle=False))
    reference = unit_matrix(np.load(features / "reference_embeddings.npy", allow_pickle=False))
    rows = episode["prototype"]
    if json.loads((features / "reference_ids.json").read_text()) != [row_id(r) for r in rows]:
        raise ValueError("Reference ID alignment mismatch")
    if json.loads((features / "reference_labels.json").read_text()) != [r["label"] for r in rows]:
        raise ValueError("Reference label alignment mismatch")
    if query.shape != (len(ids), 2560) or reference.shape != (len(rows), 2560):
        raise ValueError("Candidate embedding dimensions differ from pinned backbone")
    prototypes = read_prototypes(features / "prototypes.safetensors", (len(labels), query.shape[1]))
    if not np.isfinite(prototypes).all() or np.any(
        np.abs(np.linalg.norm(prototypes, axis=1) - 1) > 0.002
    ):
        raise ValueError("Invalid normalized prototypes")
    rebuilt = []
    for label in labels:
        mean = reference[[i for i, r in enumerate(rows) if r["label"] == label]].mean(axis=0)
        rebuilt.append(mean / max(float(np.linalg.norm(mean)), 1e-12))
    rebuilt = np.asarray(rebuilt).astype(np.float16).astype(np.float32)
    prototype_error = float(np.max(np.abs(rebuilt - prototypes)))
    matrix = np.load(features / "distances.npy", allow_pickle=False)
    if matrix.shape != (len(ids), len(labels)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid candidate distance matrix")
    recomputed = 1 - np.clip(query @ prototypes.T, -1, 1)
    distance_error = float(np.max(np.abs(matrix - recomputed)))
    if (
        prototype_error > plan["config"]["prototype_math_max_abs"]
        or distance_error > plan["config"]["distance_math_max_abs"]
    ):
        raise ValueError("Reference/prototype/distance numerical consistency failed")
    generated = load_rows(features / "generated_predictions.jsonl")
    if [row_id(r) for r in generated] != ids or any(
        set(r) != {"source_sample_id", "generated_label"} or r["generated_label"] not in labels
        for r in generated
    ):
        raise ValueError("Actual generated predictions invalid or misaligned")
    generation = manifest["generation"]
    require_fields(
        generation,
        {
            "prediction_source": "actual_greedy_constrained_generation",
            "system_prompt": "candidate_set",
            "candidate_labels": labels,
            "oos_in_decoder": False,
            "teacher_forced": False,
            "do_sample": False,
            "max_new_tokens": 32,
            "row_count": len(ids),
        },
        "Invalid serving generation lineage",
    )
    if not 1 <= generation["maximum_legal_label_tokens"] <= 32:
        raise ValueError("Invalid generation token budget")
    require_fields(
        manifest["unknown_scoring"],
        {
            "formula": plan["config"]["unknown"]["novelty_score"],
            "candidate_labels": labels,
            "raw_vocabulary_log_probabilities": True,
            "completion_includes_eos": True,
            "comparison_label_source": "actual_greedy_known_generation",
            "evaluation_targets_accessed": False,
            "scored_completions": 2 * len(ids),
        },
        "Unknown scoring lineage mismatch",
    )
    known_logp = np.load(features / "known_logp.npy", allow_pickle=False)
    unknown_logp = np.load(features / "unknown_logp.npy", allow_pickle=False)
    margin = np.load(features / "unknown_margin.npy", allow_pickle=False)
    if any(
        a.shape != (len(ids),) or not np.isfinite(a).all()
        for a in [known_logp, unknown_logp, margin]
    ):
        raise ValueError("Invalid unknown likelihood array")
    if (
        (known_logp > 1e-6).any()
        or (unknown_logp > 1e-6).any()
        or not np.array_equal(margin, unknown_logp - known_logp)
    ):
        raise ValueError("Unknown margin differs from raw completion likelihoods")
    return (
        matrix,
        margin,
        np.array([r["generated_label"] for r in generated]),
        {
            "prototype_max_abs": prototype_error,
            "distance_max_abs": distance_error,
            "transformer_only_forward_max_abs": parity,
        },
    )


def screening_checks(folds, config):
    method = config["primary_calibration"]
    baseline = [f["arms"]["candidate_ce"]["prototype_cosine"]["methods"][method] for f in folds]
    candidate = [f["arms"]["candidate_unknown"]["unknown_margin"]["methods"][method] for f in folds]
    return {
        "all_pairs_have_zero_skipped_optimizer_updates": all(f["valid_pair"] for f in folds),
        "known_fpr_upper_all_folds_below_3pct": all(
            r["known_fpr_upper"] < config["screening"]["known_fpr_upper_all_folds_below"]
            for r in candidate
        ),
        "pseudo_total_strictly_above_matched_ce_cosine": sum(
            r["pseudo"]["flagged"] for r in candidate
        )
        > sum(r["pseudo"]["flagged"] for r in baseline),
        "ood_f1_each_fold_at_least_matched_ce_cosine": all(
            a["ood_f1"] >= b["ood_f1"] for a, b in zip(candidate, baseline, strict=True)
        ),
        "generated_old_new_f1_each_fold_at_least_matched_ce_cosine": all(
            a[f"generated_{group}_macro_f1"] >= b[f"generated_{group}_macro_f1"]
            for a, b in zip(candidate, baseline, strict=True)
            for group in ["old", "new"]
        ),
    }


def paired_decisions(ids, target, calibration, hidden, baseline, candidate):
    mask = ~calibration & np.isin(target, hidden)
    return {
        key: {"count": int(selected.sum()), "ids": np.asarray(ids)[selected].tolist()}
        for key, selected in {
            "gained": mask & ~baseline & candidate,
            "lost": mask & baseline & ~candidate,
            "both_detected": mask & baseline & candidate,
            "both_missed": mask & ~baseline & ~candidate,
        }.items()
    }


def analyze(destination=None, output=None):
    from pipelines.run_unknown_stage1 import DEFAULT, PARENT, verify_lock

    destination = destination or DEFAULT
    if (destination / "results.json").exists() or (destination / "scores").exists():
        raise ValueError("Preserve existing analysis artifacts")
    plan, parent = verify_lock(destination)
    output = output or destination / "download/unknown_stage1"
    lock_hash = sha256_file(destination / "lock.json")
    require_fields(
        json.loads((output / "complete.json").read_text()),
        {
            "lock_sha256": lock_hash,
            "episodes": plan["episodes"],
            "arms": plan["arms"],
        },
        "Incomplete unknown suite",
    )
    execution = json.loads((output / "execution.json").read_text())
    require_fields(
        execution,
        {
            "script_sha256": sha256_file(destination / "job/run.py"),
            "world_size_per_arm": 1,
        },
        "Execution lineage mismatch",
    )
    if execution["gpu_count"] < 1:
        raise ValueError("Missing GPU execution")
    data = expand_payload(json.loads((destination / "payload.json").read_text()))
    truth = load_rows(PARENT / "audit_rows.jsonl")
    ids = [row_id(r) for r in truth]
    if ids != [row_id(r) for r in data["evaluation"]]:
        raise ValueError("Audit and GPU evaluation IDs differ")
    calibration = np.isin(ids, parent["calibration_ids"])
    target = np.asarray([r["original_label"] for r in truth])
    folds, stored = [], {}
    for episode in data["episodes"]:
        name = episode["name"]
        print(f"Validating and analyzing both unknown-objective arms: {name}", flush=True)
        if validate_episode(episode, data["evaluation"]) != plan["episode_counts"][name]:
            raise ValueError("Episode corpus mismatch")
        arms, manifests, numerical, score_vectors = {}, {}, {}, {}
        for arm in plan["arms"]:
            root = output / name / arm
            train = validate_training(root, name, arm, plan, episode, lock_hash)
            matrix, margin, generated, audit = validate_features(
                root, name, arm, plan, episode, ids, train, lock_hash
            )
            arms[arm] = {}
            for score_name, scores in [
                ("prototype_cosine", matrix.min(axis=1)),
                ("unknown_margin", margin),
            ]:
                measured, values = measure_candidate(
                    scores[:, None],
                    generated,
                    truth,
                    calibration,
                    episode["hidden_intents"],
                    parent,
                )
                measured["prediction_source"] = "actual_candidate_set_greedy_known_generation"
                measured["rejection_score"] = score_name
                arms[arm][score_name] = measured
                score_vectors[f"{arm}/{score_name}"] = values
            manifests[arm], numerical[arm] = train, audit
        paired = {}
        contrasts = {
            "primary_bundle": ("candidate_ce/prototype_cosine", "candidate_unknown/unknown_margin"),
            "same_margin_training": (
                "candidate_ce/unknown_margin",
                "candidate_unknown/unknown_margin",
            ),
            "same_cosine_training": (
                "candidate_ce/prototype_cosine",
                "candidate_unknown/prototype_cosine",
            ),
            "score_only_on_control": (
                "candidate_ce/prototype_cosine",
                "candidate_ce/unknown_margin",
            ),
        }
        for contrast, (baseline_key, candidate_key) in contrasts.items():
            paired[contrast] = {}
            for method in arms["candidate_ce"]["prototype_cosine"]["methods"]:
                decisions = []
                for key in [baseline_key, candidate_key]:
                    arm, score_name = key.split("/")
                    decisions.append(
                        score_vectors[key] >= arms[arm][score_name]["methods"][method]["threshold"]
                    )
                paired[contrast][method] = paired_decisions(
                    ids,
                    target,
                    calibration,
                    episode["hidden_intents"],
                    *decisions,
                )
        folds.append(
            {
                "episode": name,
                "hidden_intents": episode["hidden_intents"],
                "arms": arms,
                "valid_pair": all(m["skipped_optimizer_steps"] == 0 for m in manifests.values()),
                "paired_pseudo": paired,
                "numerical_audit": numerical,
                "training_audit": {
                    arm: {
                        k: m[k]
                        for k in [
                            "parent_adapter_sha256",
                            "adapter_sha256",
                            "optimizer_step_attempts",
                            "skipped_optimizer_steps",
                            "realized_optimizer_steps",
                            "sampler_epoch_sha256",
                            "training_token_audit",
                            "training_seconds",
                        ]
                    }
                    for arm, m in manifests.items()
                },
            }
        )
        stored[f"{name}.npz"] = {"event_ids": np.asarray(ids), **score_vectors}
    aggregate = {}
    for arm in plan["arms"]:
        aggregate[arm] = {}
        for score_name in ["prototype_cosine", "unknown_margin"]:
            aggregate[arm][score_name] = {}
            for method in folds[0]["arms"][arm][score_name]["methods"]:
                rows = [f["arms"][arm][score_name]["methods"][method] for f in folds]
                total, n = (
                    sum(r["pseudo"]["flagged"] for r in rows),
                    sum(r["pseudo"]["n"] for r in rows),
                )
                aggregate[arm][score_name][method] = {
                    "pseudo_detected": total,
                    "pseudo_n": n,
                    "pseudo_recall": total / n,
                    "known_fpr_upper_all_folds_below_3pct": all(
                        r["known_fpr_upper"] < 0.03 for r in rows
                    ),
                    "ood_f1_by_fold": [r["ood_f1"] for r in rows],
                }
    checks = screening_checks(folds, plan["config"])
    report = {
        "mode": "candidate_unknown_stage1_development",
        "lock_sha256": lock_hash,
        "parent_lock_sha256": plan["parent_lock_sha256"],
        "promotion_eligible": False,
        "training_performed": True,
        "additional_labels": 0,
        "test_accessed": False,
        "generated_label_f1_measured": True,
        "aggregate": aggregate,
        "folds": folds,
        "primary_calibration": plan["config"]["primary_calibration"],
        "primary_screening": checks,
        "primary_screening_passed": all(checks.values()),
        "interpretation_status": "fixed_step_development"
        if checks["all_pairs_have_zero_skipped_optimizer_updates"]
        else "inconclusive_optimizer_skips",
        "limitations": plan["limitations"],
    }
    folder = destination / "scores"
    folder.mkdir(exist_ok=False)
    for filename, values in stored.items():
        np.savez(folder / filename, **values)
    report["score_artifact_sha256"] = {
        f"scores/{name}": sha256_file(folder / name) for name in stored
    }
    write_json(destination / "results.json", report)
    return report
