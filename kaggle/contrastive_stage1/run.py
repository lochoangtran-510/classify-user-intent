"""Locked paired Stage-1 objectives; no evaluation targets are sent to the GPU."""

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

CONFIG = json.loads(r"""__CONTRASTIVE_STAGE1_CONFIG__""")
OUT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")) / "contrastive_stage1"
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
        raise ValueError("Each paired arm must use one independent GPU process")
    data = payload()
    episode = next(e for e in data["episodes"] if e["name"] == name)
    counts = validate_episode(episode, data["evaluation"])  # noqa: F821
    parent = verified_parent(name)
    if json.loads((parent / "training_manifest.json").read_text())["hidden_intents"] != episode[
        "hidden_intents"
    ]:
        raise ValueError("Parent hidden-intent partition differs")
    destination = OUT / name / arm / "adapter"
    if destination.exists():
        raise ValueError("Refuse to overwrite paired training")
    destination.parent.mkdir(parents=True, exist_ok=True)
    set_seed(CONFIG["seed"])
    tokenizer = AutoTokenizer.from_pretrained(parent)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    maximum = CONFIG["model"]["max_length"]
    label_to_id = {label: i for i, label in enumerate(episode["labels"])}

    class Rows(Dataset):
        def __init__(self):
            self.rows = []
            for row in episode["stage1"]:
                prompt = messages(row["text"], "stage1")
                start = tokenizer.apply_chat_template(
                    prompt, tokenize=True, add_generation_prompt=True
                )
                full = tokenizer.apply_chat_template(
                    [*prompt, {"role": "assistant", "content": row["label"]}],
                    tokenize=True,
                    add_generation_prompt=False,
                )
                if full[: len(start)] != start or len(start) >= min(len(full), maximum):
                    raise ValueError(f"Template prefix/truncation failure: {row_id(row)}")  # noqa: F821
                detector_prompt = tokenizer.apply_chat_template(
                    messages(row["text"]), tokenize=True, add_generation_prompt=True
                )
                if len(detector_prompt) > maximum:
                    raise ValueError(f"Detector prompt truncated: {row_id(row)}")  # noqa: F821
                self.rows.append(
                    {
                        "full": full[:maximum],
                        "start": len(start),
                        "detector_prompt": detector_prompt,
                        "class_id": -1 if row["label"] == "oos" else label_to_id[row["label"]],
                        "row_id": row_id(row),  # noqa: F821
                    }
                )

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    dataset = Rows()

    class PairedSampler(Sampler):
        def __init__(self):
            self.epoch = 0

        def __len__(self):
            return len(dataset)

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            return iter(
                paired_epoch_order(  # noqa: F821
                    [r["label"] for r in episode["stage1"]], CONFIG["seed"], self.epoch
                )
            )

    def collate(rows):
        width = max(len(r["full"]) for r in rows)
        ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(ids)
        targets = torch.full_like(ids, -100)
        prompt_width = max(len(r["detector_prompt"]) for r in rows)
        prompt_ids = torch.full((len(rows), prompt_width), tokenizer.pad_token_id, dtype=torch.long)
        prompt_attention = torch.zeros_like(prompt_ids)
        for i, row in enumerate(rows):
            size = len(row["full"])
            values = torch.tensor(row["full"], dtype=torch.long)
            ids[i, :size] = values
            attention[i, :size] = 1
            targets[i, row["start"] : size] = values[row["start"] :]
            # Separate, left-padded prompt has no answer tokens, matching detector extraction.
            size = len(row["detector_prompt"])
            prompt_ids[i, -size:] = torch.tensor(row["detector_prompt"], dtype=torch.long)
            prompt_attention[i, -size:] = 1
        return {
            "input_ids": ids,
            "attention_mask": attention,
            "labels": targets,
            "prompt_input_ids": prompt_ids,
            "prompt_attention_mask": prompt_attention,
            "class_ids": torch.tensor([r["class_id"] for r in rows], dtype=torch.long),
            "row_ids": [r["row_id"] for r in rows],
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
    hyper = CONFIG["training"]
    batch = hyper["per_device_batch_size"]
    effective = hyper["target_effective_batch_size"]
    if effective % batch or batch % 2 or CONFIG["contrastive"]["views"] != 2:
        raise ValueError("Paired sampler requires an even microbatch and two views")
    weight = 0.0 if arm == "masked_ce" else CONFIG["contrastive"]["weight"]
    loss_sums = {"masked_ce": 0.0, "supcon": 0.0, "microbatches": 0}
    diagnostics = {}
    observed_row_ids = []
    optimizer_steps = {"attempts": 0, "skipped": 0}
    optimizer_step_trace = []

    class OptimizerAudit(TrainerCallback):
        def on_optimizer_step(self, args, state, control, **kwargs):
            optimizer_steps["attempts"] += 1
            skipped = bool(trainer.accelerator.optimizer_step_was_skipped)
            optimizer_steps["skipped"] += int(skipped)
            optimizer_step_trace.append(
                {
                    "attempt": optimizer_steps["attempts"],
                    "skipped": skipped,
                    "scale_after_attempt": trainer.accelerator.scaler.get_scale(),
                }
            )

    class ObjectiveTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return PairedSampler()

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            observed_row_ids.extend(inputs["row_ids"])
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                labels=inputs["labels"],
                use_cache=False,
                return_dict=True,
            )
            ce_loss = outputs.loss
            if not return_outputs:
                # Release vocabulary logits before retaining two prompt graphs.
                outputs = None
            # Both arms perform both stochastic views and their backward paths. Only
            # the multiplier differs; no response/label tokens enter these forwards.
            views = []
            for _ in range(CONFIG["contrastive"]["views"]):
                # The transformer-only path bypasses Accelerator's outer-forward
                # wrapper, so give it the same fp16 autocast explicitly.
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    hidden = model.get_base_model().model(
                        input_ids=inputs["prompt_input_ids"],
                        attention_mask=inputs["prompt_attention_mask"],
                        use_cache=False,
                        return_dict=True,
                    ).last_hidden_state
                views.append(
                    detector_last_prompt(hidden, inputs["prompt_attention_mask"])  # noqa: F821
                )
            if not all(view.requires_grad for view in views):
                raise ValueError("Detector prompt embeddings must retain their training graph")
            supcon, stats = supervised_contrastive_loss(  # noqa: F821
                torch.stack(views, dim=1),
                inputs["class_ids"],
                temperature=CONFIG["contrastive"]["temperature"],
                row_ids=inputs["row_ids"],
            )
            loss = ce_loss + weight * supcon
            if not torch.isfinite(loss).all():
                raise ValueError("Nonfinite objective")
            loss_sums["masked_ce"] += float(ce_loss.detach())
            loss_sums["supcon"] += float(supcon.detach())
            loss_sums["microbatches"] += 1
            for key, value in stats.items():
                if isinstance(value, (int, float)):
                    diagnostics[key] = diagnostics.get(key, 0) + value
            if loss_sums["microbatches"] == 1:
                print(
                    f"{name}/{arm}: first microbatch masked_ce={float(ce_loss.detach()):.6f}, "
                    f"supcon={float(supcon.detach()):.6f}, graph_connected=True, "
                    f"known_anchors={stats['known_anchors']}",
                    flush=True,
                )
            return (loss, outputs) if return_outputs else loss

    args = TrainingArguments(
        output_dir=f"/kaggle/temp/contrastive-stage1-{name}-{arm}",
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
    # Each microbatch uses the historical shifted, completion-token mean CE. Trainer
    # then applies ordinary accumulation scaling to the matched paired objectives.
    trainer.model_accepts_loss_kwargs = False
    if trainer.accelerator.scaler is None:
        raise ValueError("The paired fp16 objective requires an enabled gradient scaler")
    # Replace before Trainer prepares the optimizer: AcceleratedOptimizer must
    # capture the same explicitly configured scaler that unscale/clip will use.
    scaler_initial_scale = hyper["gradient_scaler_init_scale"]
    trainer.accelerator.scaler = torch.amp.GradScaler("cuda", init_scale=scaler_initial_scale)
    if trainer.accelerator.scaler.get_scale() != scaler_initial_scale:
        raise ValueError("Configured initial gradient scale was not applied")
    started = time.monotonic()
    result = trainer.train()
    expected = math.ceil(len(dataset) / effective) * hyper["stage1_epochs"]
    expected_microbatches = math.ceil(len(dataset) / batch) * hyper["stage1_epochs"]
    if (
        trainer.state.global_step != expected
        or optimizer_steps["attempts"] != expected
        or loss_sums["microbatches"] != expected_microbatches
        or not math.isclose(trainer.state.epoch, hyper["stage1_epochs"], abs_tol=1e-8)
    ):
        raise ValueError("Unexpected optimizer steps, row exposures, or final epoch")
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)
    sampler_hashes = []
    ids = [r["row_id"] for r in dataset.rows]
    for epoch in range(hyper["stage1_epochs"]):
        order = paired_epoch_order(  # noqa: F821
            [r["label"] for r in episode["stage1"]], CONFIG["seed"], epoch
        )
        observed_epoch = observed_row_ids[epoch * len(dataset) : (epoch + 1) * len(dataset)]
        if observed_epoch != [ids[i] for i in order]:
            raise ValueError(f"Observed training order differs from locked sampler: epoch {epoch}")
        sampler_hashes.append(
            hashlib.sha256(json.dumps(observed_epoch).encode()).hexdigest()
        )
    if len(observed_row_ids) != len(dataset) * hyper["stage1_epochs"]:
        raise ValueError("Observed training row exposures differ from exactly three passes")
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
            "training_hyperparameters": CONFIG["training"],
            "checkpoint_selection": "fixed_final_epoch_no_validation",
            "validation_selection_performed": False,
            "validation_accessed": False,
            "test_accessed": False,
            "hidden_intents": episode["hidden_intents"],
            "counts": counts["stage1"],
            "optimizer_steps": trainer.state.global_step,
            "optimizer_step_attempts": optimizer_steps["attempts"],
            "skipped_optimizer_steps": optimizer_steps["skipped"],
            "realized_optimizer_steps": optimizer_steps["attempts"] - optimizer_steps["skipped"],
            "gradient_scaler_init_scale": scaler_initial_scale,
            "gradient_scaler_final_scale": trainer.accelerator.scaler.get_scale(),
            "optimizer_step_trace": optimizer_step_trace,
            "max_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "contrastive_graph_connected": True,
            "microbatches": loss_sums["microbatches"],
            "world_size": 1,
            "per_device_batch_size": batch,
            "gradient_accumulation_steps": effective // batch,
            "effective_batch_size": effective,
            "final_epoch": trainer.state.epoch,
            "contrastive_weight": weight,
            "contrastive_temperature": CONFIG["contrastive"]["temperature"],
            "contrastive_views": 2,
            "contrastive_system_prompt": "stage0",
            "contrastive_pooling": "last_prompt_token",
            "completion_system_prompt": "stage1",
            "completion_only_mask": True,
            "ce_reduction": "microbatch_shifted_completion_token_mean",
            "prompt_and_padding_targets": -100,
            "sampler": "same_intent_pairs_exactly_once_per_epoch",
            "sampler_epoch_sha256": sampler_hashes,
            "sampler_order_observed_and_verified": True,
            "observed_training_row_count": len(observed_row_ids),
            "auxiliary_forward_calls_per_microbatch": 2,
            "auxiliary_autocast_dtype": "float16",
            "oos_contrastive_anchors": 0,
            "loss_sums": loss_sums,
            "contrastive_diagnostics": diagnostics,
            "contrastive_diagnostics_aggregation": (
                "sum_of_microbatch_statistics; known_classes counts microbatch class appearances, "
                "not unique dataset classes; views_per_row is a summed per-microbatch constant"
            ),
            "training_seconds": time.monotonic() - started,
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

    def encoded_prompts(rows):
        prompts = [
            tokenizer.apply_chat_template(
                messages(r["text"]), tokenize=False, add_generation_prompt=True
            )
            for r in rows
        ]
        return tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=CONFIG["model"]["max_length"],
        ).to("cuda:0")

    def embed(rows):
        nonlocal equivalence
        parts = []
        for offset in range(0, len(rows), 8):
            encoded = encoded_prompts(rows[offset : offset + 8])
            with torch.inference_mode():
                hidden = model.get_base_model().model(
                    **encoded, use_cache=False, return_dict=True
                ).last_hidden_state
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
    save_file({"prototypes": prototypes.half().contiguous()}, str(target / "prototypes.safetensors"))
    write_json(target / "labels.json", episode["labels"])
    write_json(target / "event_ids.json", [row_id(r) for r in data["evaluation"]])  # noqa: F821

    # Historical serving decoder: prompt only, greedy generation constrained to
    # retained known labels. Rejection is applied locally after fixed calibration.
    dummy = messages("x")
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
    for offset in range(0, len(data["evaluation"]), 8):
        rows = data["evaluation"][offset : offset + 8]
        encoded = encoded_prompts(rows)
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
                max_new_tokens=32,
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
                "system_prompt": "stage0",
                "candidate_labels": episode["labels"],
                "oos_in_decoder": False,
                "teacher_forced": False,
                "do_sample": False,
                "max_new_tokens": 32,
                "maximum_legal_label_tokens": max(map(len, sequences)),
                "row_count": len(predictions),
                "seconds": time.monotonic() - generation_started,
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
    parser.add_argument("--arm", choices=["masked_ce", "masked_ce_supcon"])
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

    count = torch.cuda.device_count()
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
