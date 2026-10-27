"""Locked candidate-set CE versus unknown-aware Stage-1 training."""

import argparse
import base64
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

exec(__EPISODE_VALIDATION_SOURCE__)  # noqa: S102, F821
exec(__CONTRASTIVE_OBJECTIVE_SOURCE__)  # noqa: S102, F821
exec(__UNKNOWN_OBJECTIVE_SOURCE__)  # noqa: S102, F821

CONFIG = json.loads(r"""__UNKNOWN_STAGE1_CONFIG__""")
OUT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")) / "unknown_stage1"
SYSTEMS = {
    "stage0": (
        "You are an intent classification model. Given one user utterance, predict its canonical "
        "intent label. Return exactly one label. If the utterance is out of scope, return oos. "
        "Output only the label without explanation, JSON, prefix, punctuation, or additional text."
    ),
    "stage1": (
        "You are an intent classification model. Given one user utterance, predict its "
        "canonical intent label. Return exactly one label. If the utterance is out of "
        "scope, return oos. Output only the label without explanation or punctuation."
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def payload():
    raw = zlib.decompress(base64.b64decode(CONFIG["payload"]))
    if hashlib.sha256(raw).hexdigest() != CONFIG["payload_sha256"]:
        raise ValueError("Payload hash mismatch")
    value = expand_payload(json.loads(raw))  # noqa: F821
    if [e["name"] for e in value["episodes"]] != CONFIG["episodes"]:
        raise ValueError("Episode names differ from locked configuration")
    if any(set(row) != {"source_sample_id", "text"} for row in value["evaluation"]):
        raise ValueError("Evaluation payload must contain IDs and utterances only")
    return value


def source_root():
    matches = [
        p.parent
        for p in Path("/kaggle/input").rglob("complete.json")
        if digest(p) == CONFIG["parent_complete_sha256"]
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one immutable V0 suite, found {len(matches)}")
    return matches[0]


def verified_parent(name):
    root = source_root() / name
    expected = CONFIG["parent_files"][name]
    if not expected or any(not p.startswith("stage0/") for p in expected):
        raise ValueError("Only the cold episode's Stage-0 parent can initialize Stage-1")
    for relative, sha in expected.items():
        if digest(root / relative) != sha:
            raise ValueError(f"Parent artifact changed: {name}/{relative}")
    parent = root / "stage0"
    manifest = json.loads((parent / "training_manifest.json").read_text())
    if (
        manifest["episode"] != name
        or manifest["stage"] != "stage0"
        or manifest["lock_sha256"] != CONFIG["parent_lock_sha256"]
        or manifest["adapter_sha256"] != digest(parent / "adapter_model.safetensors")
        or manifest["base_revision"] != CONFIG["model"]["revision"]
    ):
        raise ValueError("Stage-0 lineage mismatch")
    return parent


def messages(text, stage="stage0"):
    return [
        {"role": "system", "content": SYSTEMS[stage]},
        {
            "role": "user",
            "content": f"Classify the intent of the following utterance:\n{text.strip()}",
        },
    ]


def backbone():
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    torch.cuda.set_device(0)
    base = CONFIG["model"]
    model = AutoModelForCausalLM.from_pretrained(
        base["id"],
        revision=base["revision"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
        device_map={"": 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    if not model.is_loaded_in_4bit or model.config._commit_hash != base["revision"]:
        raise ValueError("Base model lineage mismatch")
    return model


def train(name, arm):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from torch.utils.data import Dataset, Sampler
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

    if arm not in CONFIG["arms"] or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Each arm must use one independent GPU process")
    data = payload()
    episode = next(e for e in data["episodes"] if e["name"] == name)
    counts = validate_episode(episode, data["evaluation"])  # noqa: F821
    parent = verified_parent(name)
    if (
        json.loads((parent / "training_manifest.json").read_text())["hidden_intents"]
        != episode["hidden_intents"]
    ):
        raise ValueError("Parent hidden partition mismatch")
    destination = OUT / name / arm / "adapter"
    if destination.exists():
        raise ValueError("Refuse to overwrite paired training")
    destination.parent.mkdir(parents=True, exist_ok=True)
    set_seed(CONFIG["seed"])
    tokenizer = AutoTokenizer.from_pretrained(parent)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    hyper = CONFIG["training"]
    batch, effective = hyper["per_device_batch_size"], hyper["target_effective_batch_size"]
    if effective % batch:
        raise ValueError("Invalid effective batch")

    class Rows(Dataset):
        def __init__(self):
            self.epochs, self.audits = [], []
            for epoch in range(hyper["stage1_epochs"]):
                encoded, audit = encode_training_epoch(  # noqa: F821
                    episode["stage1"],
                    episode["labels"],
                    arm,
                    CONFIG["seed"],
                    epoch,
                    tokenizer,
                    CONFIG["candidate_max_length"],
                )
                self.epochs.append(encoded)
                self.audits.append(audit)
            if self.audits != CONFIG["training_preflight"][name][arm]:
                raise ValueError("GPU tokenizer/views differ from locked CPU preflight")

        def __len__(self):
            return len(episode["stage1"])

        def __getitem__(self, key):
            epoch, index = key
            row = self.epochs[epoch][index]
            return {**row, "epoch": epoch}

    dataset = Rows()
    # Validate full-candidate inference lengths before allocating the model.
    for row in data["evaluation"]:
        ids = tokenizer.apply_chat_template(
            candidate_messages(row["text"], episode["labels"]),  # noqa: F821
            tokenize=True,
            add_generation_prompt=True,
        )
        if len(ids) + CONFIG["generation"]["max_new_tokens"] > CONFIG["candidate_max_length"]:
            raise ValueError("Full-candidate evaluation prompt exceeds locked length")

    class PairedSampler(Sampler):
        def __init__(self):
            self.epoch = 0

        def __len__(self):
            return len(dataset)

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            order = paired_epoch_order(  # noqa: F821
                [r["label"] for r in episode["stage1"]], CONFIG["seed"], self.epoch
            )
            return iter((self.epoch, index) for index in order)

    def collate(rows):
        width = max(len(r["full"]) for r in rows)
        ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(ids)
        targets = torch.full_like(ids, -100)
        for i, row in enumerate(rows):
            size = len(row["full"])
            values = torch.tensor(row["full"], dtype=torch.long)
            ids[i, :size] = values
            attention[i, :size] = 1
            targets[i, row["start"] : size] = values[row["start"] :]
        return {
            "input_ids": ids,
            "attention_mask": attention,
            "labels": targets,
            "row_ids": [r["row_id"] for r in rows],
            "epochs": [r["epoch"] for r in rows],
        }

    model = backbone()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = PeftModel.from_pretrained(model, parent, is_trainable=True)
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("Stage-1 adapter must be trainable")
    observed = []
    loss_sums = {"row_mean_completion_ce": 0.0, "microbatches": 0}
    steps = {"attempts": 0, "skipped": 0}
    step_trace = []

    class OptimizerAudit(TrainerCallback):
        def on_optimizer_step(self, args, state, control, **kwargs):
            steps["attempts"] += 1
            skipped = bool(trainer.accelerator.optimizer_step_was_skipped)
            steps["skipped"] += int(skipped)
            step_trace.append(
                {
                    "attempt": steps["attempts"],
                    "skipped": skipped,
                    "scale_after_attempt": trainer.accelerator.scaler.get_scale(),
                }
            )

    class ObjectiveTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return PairedSampler()

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            observed.extend(zip(inputs["epochs"], inputs["row_ids"], strict=True))
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                return_dict=True,
            )
            loss = -completion_log_probabilities(outputs.logits, inputs["labels"]).mean()  # noqa: F821
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite masked completion loss")
            loss_sums["row_mean_completion_ce"] += float(loss.detach())
            loss_sums["microbatches"] += 1
            if loss_sums["microbatches"] == 1:
                print(
                    f"{name}/{arm}: first masked row-mean CE={float(loss.detach()):.6f}", flush=True
                )
            return (loss, outputs) if return_outputs else loss

    args = TrainingArguments(
        output_dir=f"/kaggle/temp/unknown-stage1-{name}-{arm}",
        num_train_epochs=hyper["stage1_epochs"],
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=effective // batch,
        learning_rate=hyper["learning_rate"],
        weight_decay=hyper["weight_decay"],
        warmup_ratio=hyper["warmup_ratio"],
        max_grad_norm=hyper["max_grad_norm"],
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no",
        save_strategy="no",
        load_best_model_at_end=False,
        logging_steps=20,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=CONFIG["seed"],
        data_seed=CONFIG["seed"],
    )
    trainer = ObjectiveTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collate,
        callbacks=[OptimizerAudit()],
    )
    trainer.model_accepts_loss_kwargs = False
    if trainer.accelerator.scaler is None:
        raise ValueError("FP16 requires an enabled gradient scaler")
    trainer.accelerator.scaler = torch.amp.GradScaler(
        "cuda", init_scale=hyper["gradient_scaler_init_scale"]
    )
    started = time.monotonic()
    result = trainer.train()
    expected = math.ceil(len(dataset) / effective) * hyper["stage1_epochs"]
    expected_micro = math.ceil(len(dataset) / batch) * hyper["stage1_epochs"]
    if (
        trainer.state.global_step != expected
        or steps["attempts"] != expected
        or loss_sums["microbatches"] != expected_micro
        or not math.isclose(trainer.state.epoch, hyper["stage1_epochs"], abs_tol=1e-8)
    ):
        raise ValueError("Unexpected optimizer steps or final epoch")
    sampler_hashes = []
    for epoch in range(hyper["stage1_epochs"]):
        order = paired_epoch_order(  # noqa: F821
            [r["label"] for r in episode["stage1"]], CONFIG["seed"], epoch
        )
        expected_rows = [(epoch, row_id(episode["stage1"][i])) for i in order]  # noqa: F821
        actual = observed[epoch * len(dataset) : (epoch + 1) * len(dataset)]
        if actual != expected_rows:
            raise ValueError("Actual epoch/row exposure differs from locked plan")
        sampler_hashes.append(
            hashlib.sha256(json.dumps([r[1] for r in actual]).encode()).hexdigest()
        )
    if len(observed) != len(dataset) * hyper["stage1_epochs"]:
        raise ValueError("Unexpected total row exposures")
    if sampler_hashes != CONFIG["sampler_epoch_sha256"][name]:
        raise ValueError("Sampler hash mismatch")
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)
    write_json(
        destination / "training_manifest.json",
        {
            "episode": name,
            "arm": arm,
            "stage": "stage1",
            "lock_sha256": CONFIG["lock_sha256"],
            "payload_sha256": CONFIG["payload_sha256"],
            "parent_lock_sha256": CONFIG["parent_lock_sha256"],
            "parent_adapter_sha256": digest(parent / "adapter_model.safetensors"),
            "parent_files": CONFIG["parent_files"][name],
            "adapter_sha256": digest(destination / "adapter_model.safetensors"),
            "adapter_config_sha256": digest(destination / "adapter_config.json"),
            "initialization": "own_cold_episode_stage0",
            "base_revision": CONFIG["model"]["revision"],
            "seed": CONFIG["seed"],
            "qlora": CONFIG["qlora"],
            "training_hyperparameters": hyper,
            "checkpoint_selection": "fixed_final_epoch_no_validation",
            "validation_accessed": False,
            "validation_selection_performed": False,
            "test_accessed": False,
            "hidden_intents": episode["hidden_intents"],
            "counts": counts["stage1"],
            "optimizer_steps": trainer.state.global_step,
            "optimizer_step_attempts": steps["attempts"],
            "skipped_optimizer_steps": steps["skipped"],
            "realized_optimizer_steps": steps["attempts"] - steps["skipped"],
            "gradient_scaler_init_scale": hyper["gradient_scaler_init_scale"],
            "gradient_scaler_final_scale": trainer.accelerator.scaler.get_scale(),
            "optimizer_step_trace": step_trace,
            "world_size": 1,
            "per_device_batch_size": batch,
            "gradient_accumulation_steps": effective // batch,
            "effective_batch_size": effective,
            "final_epoch": trainer.state.epoch,
            "microbatches": loss_sums["microbatches"],
            "completion_only_mask": True,
            "prompt_and_padding_targets": -100,
            "ce_reduction": CONFIG["unknown"]["ce_reduction"],
            "unknown_config": CONFIG["unknown"],
            "candidate_max_length": CONFIG["candidate_max_length"],
            "training_token_audit": dataset.audits,
            "sampler_epoch_sha256": sampler_hashes,
            "sampler_order_observed_and_verified": True,
            "observed_training_row_count": len(observed),
            "auxiliary_forward_calls_per_microbatch": 0,
            "contrastive_weight": 0.0,
            "loss_sums": loss_sums,
            "training_seconds": time.monotonic() - started,
            "max_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "metrics": result.metrics,
        },
    )


def features(name, arm):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    data = payload()
    episode = next(e for e in data["episodes"] if e["name"] == name)
    counts = validate_episode(episode, data["evaluation"])  # noqa: F821
    root = OUT / name / arm
    adapter = root / "adapter"
    manifest = json.loads((adapter / "training_manifest.json").read_text())
    if (
        digest(adapter / "adapter_model.safetensors") != manifest["adapter_sha256"]
        or manifest["lock_sha256"] != CONFIG["lock_sha256"]
        or manifest["arm"] != arm
    ):
        raise ValueError("Final adapter lineage mismatch")
    model = PeftModel.from_pretrained(backbone(), adapter, is_trainable=False).eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    tokenizer.padding_side = "left"
    started = time.monotonic()
    equivalence = None

    def encoded_prompts(rows, candidate=False):
        prompts = [
            tokenizer.apply_chat_template(
                candidate_messages(r["text"], episode["labels"])  # noqa: F821
                if candidate
                else messages(r["text"]),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in rows
        ]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
        maximum = CONFIG["candidate_max_length"] if candidate else CONFIG["model"]["max_length"]
        if encoded.input_ids.shape[1] > maximum:
            raise ValueError("Inference prompt would be truncated")
        return encoded.to("cuda:0")

    def embed(rows):
        nonlocal equivalence
        parts = []
        for offset in range(0, len(rows), 8):
            encoded = encoded_prompts(rows[offset : offset + 8])
            with torch.inference_mode():
                hidden = (
                    model.get_base_model()
                    .model(**encoded, use_cache=False, return_dict=True)
                    .last_hidden_state
                )
                values = detector_last_prompt(hidden, encoded.attention_mask)  # noqa: F821
                if equivalence is None:
                    historical = model(
                        **encoded, output_hidden_states=True, use_cache=False, return_dict=True
                    )
                    pooled = F.normalize(historical.hidden_states[-1][:, -1, :].float(), dim=-1)
                    equivalence = float((values - pooled).abs().max())
                    if equivalence > 1e-6:
                        raise ValueError(f"Detector-forward pooling parity failed: {equivalence}")
                parts.append(values.cpu())
            if offset % 400 == 0:
                print(
                    f"{name}/{arm}: embedded {min(offset + 8, len(rows))}/{len(rows)}", flush=True
                )
        return torch.cat(parts)

    reference_embeddings = embed(episode["prototype"])
    prototypes = (
        torch.stack(
            [
                F.normalize(
                    reference_embeddings[
                        [i for i, r in enumerate(episode["prototype"]) if r["label"] == label]
                    ].mean(0),
                    dim=0,
                )
                for label in episode["labels"]
            ]
        )
        .half()
        .float()
    )
    embeddings = embed(data["evaluation"])
    distances = (1 - (embeddings @ prototypes.T).clamp(-1, 1)).numpy()
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite feature matrix")
    target = root / "features"
    target.mkdir(exist_ok=False)
    np.save(target / "reference_embeddings.npy", reference_embeddings.numpy())
    write_json(target / "reference_ids.json", [row_id(r) for r in episode["prototype"]])  # noqa: F821
    write_json(target / "reference_labels.json", [r["label"] for r in episode["prototype"]])
    np.save(target / "distances.npy", distances)
    np.save(target / "embeddings.npy", embeddings.numpy())
    save_file(
        {"prototypes": prototypes.half().contiguous()}, str(target / "prototypes.safetensors")
    )
    write_json(target / "labels.json", episode["labels"])
    write_json(target / "event_ids.json", [row_id(r) for r in data["evaluation"]])  # noqa: F821

    # Full candidate-set greedy known generation; the oos likelihood is scored
    # separately and calibrated locally using known calibration only.
    dummy = candidate_messages("x", episode["labels"])  # noqa: F821
    prompt = tokenizer.apply_chat_template(dummy, tokenize=True, add_generation_prompt=True)
    sequences = []
    for label in episode["labels"]:
        full = tokenizer.apply_chat_template(
            [*dummy, {"role": "assistant", "content": label}],
            tokenize=True,
            add_generation_prompt=False,
        )
        if full[: len(prompt)] != prompt:
            raise ValueError("Cannot construct constrained label sequence")
        suffix = full[len(prompt) :]
        eos = tokenizer.eos_token_id
        suffix = suffix[: suffix.index(eos) + 1] if eos in suffix else [*suffix, eos]
        sequences.append(tuple(suffix))
    if max(map(len, sequences)) > 32:
        raise ValueError("Known label exceeds fixed generation cap")
    predictions = []
    generation_started = time.monotonic()
    for offset in range(0, len(data["evaluation"]), CONFIG["generation"]["batch_size"]):
        rows = data["evaluation"][offset : offset + CONFIG["generation"]["batch_size"]]
        encoded = encoded_prompts(rows, candidate=True)
        width = encoded.input_ids.shape[1]

        def constraint(_batch_id, generated, prompt_width=width):
            prefix = tuple(generated[prompt_width:].tolist())
            return sorted(
                {
                    seq[len(prefix)]
                    for seq in sequences
                    if len(seq) > len(prefix) and seq[: len(prefix)] == prefix
                }
            ) or [tokenizer.eos_token_id]

        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=CONFIG["generation"]["max_new_tokens"],
                do_sample=False,
                prefix_allowed_tokens_fn=constraint,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        decoded = tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
        for row, value in zip(rows, decoded, strict=True):
            label = value.strip()
            if label not in episode["labels"]:
                raise ValueError(f"Invalid constrained generation: {label}")
            predictions.append({"source_sample_id": row_id(row), "generated_label": label})  # noqa: F821
        if offset % 400 == 0:
            print(
                f"{name}/{arm}: generated {min(offset + 8, len(data['evaluation']))}/"
                f"{len(data['evaluation'])}",
                flush=True,
            )
    with (target / "generated_predictions.jsonl").open("w") as stream:
        for row in predictions:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    generation_seconds = time.monotonic() - generation_started
    score_started = time.monotonic()
    logps = []
    scoring_rows = []
    for row, prediction in zip(data["evaluation"], predictions, strict=True):
        prompt_messages = candidate_messages(row["text"], episode["labels"])  # noqa: F821
        for label in [prediction["generated_label"], "oos"]:
            full, start, _ = encode_completion(  # noqa: F821
                tokenizer, prompt_messages, label, CONFIG["candidate_max_length"]
            )
            scoring_rows.append((full, start))
    for offset in range(0, len(scoring_rows), CONFIG["score_batch_size"]):
        rows = scoring_rows[offset : offset + CONFIG["score_batch_size"]]
        width = max(len(full) for full, _ in rows)
        ids = torch.full(
            (len(rows), width), tokenizer.pad_token_id, dtype=torch.long, device="cuda"
        )
        attention = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for i, (full, start) in enumerate(rows):
            values = torch.tensor(full, dtype=torch.long, device="cuda")
            ids[i, : len(full)] = values
            attention[i, : len(full)] = 1
            labels[i, start : len(full)] = values[start:]
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
            values = completion_log_probabilities(logits, labels)  # noqa: F821
            logps.extend(values.cpu().tolist())
        del logits
        if offset % 800 == 0:
            print(
                f"{name}/{arm}: scored {min(offset + len(rows), len(scoring_rows))}/"
                f"{len(scoring_rows)} completions",
                flush=True,
            )
    logps = np.asarray(logps, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(logps).all() or (logps > 1e-6).any():
        raise ValueError("Invalid completion log probabilities")
    np.save(target / "known_logp.npy", logps[:, 0])
    np.save(target / "unknown_logp.npy", logps[:, 1])
    np.save(target / "unknown_margin.npy", logps[:, 1] - logps[:, 0])
    score_seconds = time.monotonic() - score_started
    names = [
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
    ]
    write_json(
        target / "manifest.json",
        {
            "episode": name,
            "arm": arm,
            "lock_sha256": CONFIG["lock_sha256"],
            "payload_sha256": CONFIG["payload_sha256"],
            "adapter_sha256": manifest["adapter_sha256"],
            "prototype_counts": counts["prototype"],
            "prototype_source": "episode_finetune_rows_only",
            "pooling": "last_prompt_token",
            "system_prompt": "stage0",
            "transformer_only_forward_parity_max_abs": equivalence,
            "test_accessed": False,
            "training_performed": False,
            "audit_labels_accessed": False,
            "generation": {
                "prediction_source": "actual_greedy_constrained_generation",
                "system_prompt": "candidate_set",
                "candidate_labels": episode["labels"],
                "oos_in_decoder": False,
                "teacher_forced": False,
                "do_sample": False,
                "max_new_tokens": 32,
                "maximum_legal_label_tokens": max(map(len, sequences)),
                "row_count": len(predictions),
                "seconds": generation_seconds,
            },
            "unknown_scoring": {
                "formula": CONFIG["unknown"]["novelty_score"],
                "candidate_labels": episode["labels"],
                "raw_vocabulary_log_probabilities": True,
                "completion_includes_eos": True,
                "comparison_label_source": "actual_greedy_known_generation",
                "evaluation_targets_accessed": False,
                "scored_completions": len(scoring_rows),
                "seconds": score_seconds,
            },
            "extraction_seconds": time.monotonic() - started,
            "artifact_sha256": {n: digest(target / n) for n in names},
        },
    )


def run_arm(name, arm):
    train(name, arm)
    gc.collect()
    import torch

    torch.cuda.empty_cache()
    features(name, arm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode")
    parser.add_argument("--arm", choices=["candidate_ce", "candidate_unknown"])
    args = parser.parse_args()
    if args.episode:
        if not args.arm:
            raise ValueError("Arm is required for an episode")
        run_arm(args.episode, args.arm)
        return
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "transformers==4.57.1",
            "peft==0.18.1",
            "accelerate==1.10.1",
            "bitsandbytes==0.48.2",
            "safetensors==0.6.2",
        ]
    )
    import torch

    count = min(2, torch.cuda.device_count())
    if count < 1:
        raise ValueError("CUDA required for paired Stage-1 training")
    OUT.mkdir(parents=True, exist_ok=False)
    script = str(Path(__file__).resolve())
    write_json(
        OUT / "execution.json",
        {
            "script_sha256": digest(Path(script)),
            "gpu_count": count,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(count)],
            "world_size_per_arm": 1,
        },
    )
    write_json(OUT / "resolved_config.json", {k: v for k, v in CONFIG.items() if k != "payload"})
    jobs = [(name, arm) for name in CONFIG["episodes"] for arm in CONFIG["arms"]]
    for start in range(0, len(jobs), count):
        children = []
        for gpu, (name, arm) in enumerate(jobs[start : start + count]):
            environment = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                TOKENIZERS_PARALLELISM="false",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            )
            print(f"Launching {name}/{arm} on independent GPU {gpu}", flush=True)
            children.append(
                subprocess.Popen(
                    [sys.executable, script, "--episode", name, "--arm", arm], env=environment
                )
            )
        codes = [child.wait() for child in children]
        if any(codes):
            raise RuntimeError(f"Paired Stage-1 run failed: {codes}")
    write_json(
        OUT / "complete.json",
        {
            "lock_sha256": CONFIG["lock_sha256"],
            "episodes": CONFIG["episodes"],
            "arms": CONFIG["arms"],
        },
    )


if __name__ == "__main__":
    main()
