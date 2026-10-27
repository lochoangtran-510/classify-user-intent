"""Validate and analyze paired masked-CE versus masked-CE plus SupCon development."""

import json
import math
from collections import Counter

import numpy as np
from sklearn.metrics import f1_score

from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.contrastive_objective import paired_epoch_order
from intent_mlops.retraining.frozen_detector import unit_matrix
from intent_mlops.retraining.intent_exclusion import expand_payload, row_id, validate_episode
from pipelines.run_frozen_detector import evaluate_score
from pipelines.run_intent_exclusion import load_rows, write_json


def expected_diagnostics(episode, config):
    """Expected positive/negative support from the locked once-per-ID order."""
    names = [r["label"] for r in episode["stage1"]]
    totals = Counter()
    batch, views = config["training"]["per_device_batch_size"], config["contrastive"]["views"]
    for epoch in range(config["training"]["stage1_epochs"]):
        order = paired_epoch_order(names, config["seed"], epoch)
        for start in range(0, len(order), batch):
            labels = [names[i] for i in order[start : start + batch]]
            known = [l for l in labels if l != "oos"]
            classes = Counter(known)
            totals.update(
                {
                    "rows": len(labels),
                    "known_rows": len(known),
                    "oos_rows_excluded": len(labels) - len(known),
                    "views_per_row": views,
                    "known_classes": len(classes),
                    "known_anchors": len(known) * views,
                    "anchors_with_negative": len(known) * views if len(classes) > 1 else 0,
                    "microbatches_without_negatives": int(len(classes) < 2),
                    "anchors_with_positive": len(known) * views,
                    "anchors_with_distinct_row_positive": sum(classes[l] > 1 for l in known)
                    * views,
                }
            )
    return dict(totals)


def require_fields(manifest, expected, description):
    if any(manifest.get(key) != value for key, value in expected.items()):
        bad = [key for key, value in expected.items() if manifest.get(key) != value]
        raise ValueError(f"{description}: {', '.join(bad)}")


def validate_training(root, name, arm, plan, episode, lock_hash):
    config, hyper = plan["config"], plan["config"]["training"]
    manifest = json.loads((root / "adapter/training_manifest.json").read_text())
    n = len(episode["stage1"])
    steps = math.ceil(n / hyper["target_effective_batch_size"]) * hyper["stage1_epochs"]
    microbatches = math.ceil(n / hyper["per_device_batch_size"]) * hyper["stage1_epochs"]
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
            "microbatches": microbatches,
            "world_size": 1,
            "per_device_batch_size": hyper["per_device_batch_size"],
            "gradient_accumulation_steps": hyper["target_effective_batch_size"]
            // hyper["per_device_batch_size"],
            "effective_batch_size": hyper["target_effective_batch_size"],
            "final_epoch": hyper["stage1_epochs"],
            "contrastive_weight": 0.0 if arm == "masked_ce" else config["contrastive"]["weight"],
            "contrastive_temperature": config["contrastive"]["temperature"],
            "contrastive_views": 2,
            "contrastive_system_prompt": "stage0",
            "contrastive_pooling": "last_prompt_token",
            "completion_system_prompt": "stage1",
            "completion_only_mask": True,
            "ce_reduction": "microbatch_shifted_completion_token_mean",
            "prompt_and_padding_targets": -100,
            "sampler": "same_intent_pairs_exactly_once_per_epoch",
            "sampler_epoch_sha256": plan["sampler_epoch_sha256"][name],
            "sampler_order_observed_and_verified": True,
            "observed_training_row_count": n * hyper["stage1_epochs"],
            "auxiliary_forward_calls_per_microbatch": 2,
            "auxiliary_autocast_dtype": "float16",
            "oos_contrastive_anchors": 0,
            "contrastive_graph_connected": True,
            "gradient_scaler_init_scale": hyper["gradient_scaler_init_scale"],
            "contrastive_diagnostics": expected_diagnostics(episode, config),
        },
        f"Training lineage mismatch {name}/{arm}",
    )
    skipped = manifest["skipped_optimizer_steps"]
    if type(skipped) is not int or not 0 <= skipped <= steps:
        raise ValueError("Invalid skipped optimizer count")
    if manifest["realized_optimizer_steps"] != steps - skipped:
        raise ValueError("Realized optimizer updates differ from attempts minus skips")
    trace = manifest["optimizer_step_trace"]
    if len(trace) != steps or sum(bool(x["skipped"]) for x in trace) != skipped:
        raise ValueError("Optimizer trace/count mismatch")
    for i, attempt in enumerate(trace, start=1):
        if (
            attempt["attempt"] != i
            or type(attempt["skipped"]) is not bool
            or not math.isfinite(attempt["scale_after_attempt"])
            or attempt["scale_after_attempt"] <= 0
        ):
            raise ValueError("Invalid optimizer trace")
    if (
        not math.isfinite(manifest["gradient_scaler_final_scale"])
        or manifest["gradient_scaler_final_scale"] <= 0
    ):
        raise ValueError("Invalid final gradient scaler")
    loss_sums = manifest["loss_sums"]
    if loss_sums["microbatches"] != microbatches or any(
        not math.isfinite(loss_sums[k]) or loss_sums[k] < 0 for k in ["masked_ce", "supcon"]
    ):
        raise ValueError("Invalid objective accounting")
    return manifest


def read_prototypes(path, shape):
    """Read the narrow F16 safetensors format without loading arbitrary model code."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError("Invalid prototype tensor header")
    length = int.from_bytes(raw[:8], "little")
    if not 0 < length <= len(raw) - 8:
        raise ValueError("Invalid prototype tensor header length")
    header = json.loads(raw[8 : 8 + length])
    if set(header) != {"prototypes"}:
        raise ValueError("Unexpected prototype tensor names")
    value = header["prototypes"]
    data = raw[8 + length :]
    if (
        value["dtype"] != "F16"
        or tuple(value["shape"]) != shape
        or value["data_offsets"] != [0, len(data)]
        or len(data) != math.prod(shape) * 2
    ):
        raise ValueError("Invalid prototype tensor format")
    return np.frombuffer(data, dtype="<f2").reshape(shape).astype(np.float32)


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
            "system_prompt": "stage0",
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
    return (
        matrix,
        np.array([r["generated_label"] for r in generated]),
        {
            "prototype_max_abs": prototype_error,
            "distance_max_abs": distance_error,
            "transformer_only_forward_max_abs": parity,
        },
    )


def measure_candidate(matrix, generated, truth, calibration, hidden, parent):
    scores = matrix.min(axis=1).astype(float)
    result = evaluate_score(scores, generated, truth, calibration, hidden, parent)
    for method in result["methods"].values():
        for group in ["old", "new"]:
            method[f"generated_{group}_macro_f1"] = method.pop(f"prototype_{group}_macro_f1")
    target = np.array([r["original_label"] for r in truth])
    for group in ["old", "new"]:
        retained = [l for l in parent[f"{group}_labels"] if l not in hidden]
        mask = (~calibration) & np.isin(target, retained)
        result[f"raw_generated_{group}_macro_f1"] = (
            f1_score(
                target[mask],
                generated[mask],
                labels=retained,
                average="macro",
                zero_division=0,
            )
            if retained
            else None
        )
    result["prediction_source"] = "actual_greedy_constrained_generation_then_prototype_rejection"
    return result, scores


def screening_checks(folds, config):
    method = config["primary_calibration"]
    ce = [f["arms"]["masked_ce"]["methods"][method] for f in folds]
    treated = [f["arms"]["masked_ce_supcon"]["methods"][method] for f in folds]
    return {
        "all_pairs_have_zero_skipped_optimizer_updates": all(f["valid_pair"] for f in folds),
        "known_fpr_upper_all_folds_below_3pct": all(
            r["known_fpr_upper"] < config["screening"]["known_fpr_upper_all_folds_below"]
            for r in treated
        ),
        "pseudo_total_strictly_above_matched_ce": sum(r["pseudo"]["flagged"] for r in treated)
        > sum(r["pseudo"]["flagged"] for r in ce),
        "pseudo_total_strictly_above_frozen_tolerance_641": sum(
            r["pseudo"]["flagged"] for r in treated
        )
        > config["screening"]["pseudo_total_strictly_above_frozen_tolerance"],
        "ood_f1_each_fold_at_least_matched_ce": all(
            a["ood_f1"] >= b["ood_f1"] for a, b in zip(treated, ce, strict=True)
        ),
        "generated_old_new_f1_each_fold_at_least_matched_ce": all(
            a[f"generated_{g}_macro_f1"] >= b[f"generated_{g}_macro_f1"]
            for a, b in zip(treated, ce, strict=True)
            for g in ["old", "new"]
        ),
    }


def analyze(destination=None, output=None):
    from pipelines.run_contrastive_stage1 import DEFAULT, PARENT, verify_lock

    destination = destination or DEFAULT
    if (destination / "results.json").exists():
        raise ValueError("Preserve existing results")
    plan, parent = verify_lock(destination)
    output = output or destination / "download/contrastive_stage1"
    lock_hash = sha256_file(destination / "lock.json")
    require_fields(
        json.loads((output / "complete.json").read_text()),
        {
            "lock_sha256": lock_hash,
            "episodes": plan["episodes"],
            "arms": plan["arms"],
        },
        "Incomplete or mismatched paired suite",
    )
    execution = json.loads((output / "execution.json").read_text())
    require_fields(
        execution,
        {
            "script_sha256": sha256_file(destination / "job/run.py"),
            "world_size_per_arm": 1,
        },
        "Executed worker mismatch",
    )
    if execution["gpu_count"] < 1:
        raise ValueError("Missing actual GPU execution")
    data = expand_payload(json.loads((destination / "payload.json").read_text()))
    truth = load_rows(PARENT / "audit_rows.jsonl")
    ids = [row_id(r) for r in truth]
    calibration = np.isin(ids, parent["calibration_ids"])
    target = np.array([r["original_label"] for r in truth])
    folds = []
    score_parts = {}
    for episode in data["episodes"]:
        name = episode["name"]
        if validate_episode(episode, data["evaluation"]) != plan["episode_counts"][name]:
            raise ValueError("Locked episode corpus mismatch")
        print(f"Validating and comparing {name}", flush=True)
        arms, manifests, audits, scores, paired = {}, {}, {}, {}, {}
        for arm in plan["arms"]:
            root = output / name / arm
            train = validate_training(root, name, arm, plan, episode, lock_hash)
            matrix, generated, numerical = validate_features(
                root, name, arm, plan, episode, ids, train, lock_hash
            )
            arms[arm], scores[arm] = measure_candidate(
                matrix, generated, truth, calibration, episode["hidden_intents"], parent
            )
            manifests[arm] = train
            audits[arm] = numerical
        pseudo = (~calibration) & np.isin(target, episode["hidden_intents"])
        for method in arms["masked_ce"]["methods"]:
            baseline = scores["masked_ce"] >= arms["masked_ce"]["methods"][method]["threshold"]
            primary = (
                scores["masked_ce_supcon"]
                >= arms["masked_ce_supcon"]["methods"][method]["threshold"]
            )
            paired[method] = {
                "lost": int((pseudo & baseline & ~primary).sum()),
                "gained": int((pseudo & ~baseline & primary).sum()),
                "both_detected": int((pseudo & baseline & primary).sum()),
                "both_missed": int((pseudo & ~baseline & ~primary).sum()),
            }
        valid = all(m["skipped_optimizer_steps"] == 0 for m in manifests.values())
        folds.append(
            {
                "episode": name,
                "hidden_intents": episode["hidden_intents"],
                "valid_pair": valid,
                "pair_status": "valid_fixed_steps"
                if valid
                else "inconclusive_skipped_optimizer_updates",
                "arms": arms,
                "paired_pseudo": paired,
                "numerical_audit": audits,
                "training_audit": {
                    arm: {
                        k: manifests[arm][k]
                        for k in [
                            "parent_adapter_sha256",
                            "adapter_sha256",
                            "optimizer_step_attempts",
                            "skipped_optimizer_steps",
                            "realized_optimizer_steps",
                            "sampler_epoch_sha256",
                            "contrastive_diagnostics",
                            "training_seconds",
                        ]
                    }
                    for arm in plan["arms"]
                },
            }
        )
        score_parts[f"{name}.npz"] = {"event_ids": np.asarray(ids), **scores}
    aggregate = {}
    for arm in plan["arms"]:
        aggregate[arm] = {}
        for method in folds[0]["arms"][arm]["methods"]:
            rows = [f["arms"][arm]["methods"][method] for f in folds]
            total = sum(r["pseudo"]["flagged"] for r in rows)
            n = sum(r["pseudo"]["n"] for r in rows)
            aggregate[arm][method] = {
                "pseudo_detected": total,
                "pseudo_n": n,
                "pseudo_recall": total / n,
                "known_fpr_upper_all_folds_below_3pct": all(
                    r["known_fpr_upper"] < 0.03 for r in rows
                ),
                "ood_f1_by_fold": [r["ood_f1"] for r in rows],
            }
    screening = screening_checks(folds, plan["config"])
    report = {
        "mode": "paired_stage1_masked_ce_plus_supcon_development",
        "promotion_eligible": False,
        "lock_sha256": lock_hash,
        "parent_lock_sha256": plan["parent_lock_sha256"],
        "training_performed": True,
        "additional_labels": 0,
        "test_accessed": False,
        "generated_label_f1_measured": True,
        "primary_calibration": plan["config"]["primary_calibration"],
        "aggregate": aggregate,
        "folds": folds,
        "primary_screening": screening,
        "primary_screening_passed": all(screening.values()),
        "interpretation_status": "fixed_step_development"
        if screening["all_pairs_have_zero_skipped_optimizer_updates"]
        else "inconclusive_optimizer_skips",
        "stretch_pseudo_detected_above_745": aggregate["masked_ce_supcon"]["tolerance_95pct"][
            "pseudo_detected"
        ]
        > plan["config"]["screening"]["stretch_pseudo_detected_total_exceeds"],
        "limitations": plan["limitations"],
    }
    # Validate the complete suite before writing any derived scoring artifacts.
    score_folder = destination / "scores"
    score_folder.mkdir(exist_ok=False)
    hashes = {}
    for file, values in score_parts.items():
        np.savez(score_folder / file, **values)
        hashes[f"scores/{file}"] = sha256_file(score_folder / file)
    report["score_artifact_sha256"] = hashes
    write_json(destination / "results.json", report)
    return report
