"""Kaggle entrypoint for task-free continual QLoRA from a champion adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CONFIG = json.loads(r"""__INTENT_MLOPS_CONTINUAL_CONFIG_JSON__""")
WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
TEMP_DIR = Path(os.environ.get("KAGGLE_TEMP_DIR", "/kaggle/temp"))
SNAPSHOT_DIR = WORKING_DIR / "continual_snapshot"
BUNDLE_DIR = WORKING_DIR / "qwen3_continual_bundle"
CHECKPOINT_DIR = TEMP_DIR / "qwen3_continual_checkpoints"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _install_dependencies() -> None:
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
            "pandas",
            "pyarrow",
        ]
    )


def _validate_snapshot() -> None:
    for name, expected in CONFIG["snapshot_sha256"].items():
        path = SNAPSHOT_DIR / name
        if not path.is_file() or _sha256(path) != expected:
            raise RuntimeError(f"Snapshot artifact mismatch: {name}")


def _materialize_snapshot() -> None:
    import base64
    import zlib

    files = json.loads(zlib.decompress(base64.b64decode(CONFIG["snapshot_zlib_base64"])))
    if set(files) != set(CONFIG["snapshot_sha256"]):
        raise RuntimeError("Embedded snapshot has missing or unexpected files")
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        if Path(name).name != name:
            raise RuntimeError("Invalid snapshot filename")
        (SNAPSHOT_DIR / name).write_text(content, encoding="utf-8")
    _validate_snapshot()


def _find_parent_adapter() -> Path:
    expected = CONFIG["parent_artifact"]["adapter_model_sha256"]
    candidates = list(Path("/kaggle/input").rglob("adapter_model.safetensors"))
    for model_path in candidates:
        if _sha256(model_path) == expected:
            adapter_dir = model_path.parent
            config_path = adapter_dir / "adapter_config.json"
            if (
                config_path.is_file()
                and _sha256(config_path) == CONFIG["parent_artifact"]["adapter_config_sha256"]
            ):
                return adapter_dir
    raise RuntimeError("Cannot locate the hash-verified champion adapter in Kaggle inputs")


def _emit_progress(phase: str, **fields: Any) -> None:
    payload = {"phase": phase, **fields}
    print(f"[PROGRESS] {json.dumps(payload, ensure_ascii=False, sort_keys=True)}", flush=True)


def _launch_workers() -> None:
    import torch

    gpu_count = torch.cuda.device_count()
    device_names = [torch.cuda.get_device_name(idx) for idx in range(gpu_count)] if gpu_count > 0 else []
    require_multi_gpu = bool(CONFIG.get("training", {}).get("require_multi_gpu", False))
    _emit_progress("gpu_check", gpus=gpu_count, devices=device_names, require_multi_gpu=require_multi_gpu, pct=10.0)
    if not torch.cuda.is_available() or gpu_count < 1:
        raise RuntimeError("Kaggle did not attach a CUDA GPU")
    if require_multi_gpu and gpu_count < 2:
        raise RuntimeError(
            f"Multi-GPU (2x T4) is required, but Kaggle only attached {gpu_count} GPU(s): {device_names}"
        )
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    if gpu_count > 1:
        command = [
            "accelerate",
            "launch",
            "--multi_gpu",
            "--num_processes",
            str(gpu_count),
            "--num_machines",
            "1",
            "--mixed_precision",
            "fp16",
            "--dynamo_backend",
            "no",
            "--main_process_port",
            "29513",
            str(Path(__file__).resolve()),
            "--worker",
        ]
    environment = os.environ.copy()
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(f"Launching continual training on {gpu_count} GPU(s) ({device_names}): {' '.join(command)}", flush=True)
    subprocess.check_call(command, env=environment)


def _worker() -> None:
    import gc

    import numpy as np
    import pandas as pd
    import torch
    import torch.distributed as dist
    from peft import PeftModel, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        EvalPrediction,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    seed = int(CONFIG["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)

    parent_adapter = _find_parent_adapter()
    schema = _load_json(SNAPSHOT_DIR / "label_schema.json")
    parent = _load_json(SNAPSHOT_DIR / "parent_model.json")
    old_intents = set(parent["supported_intents"])
    all_intents = [str(item["name"]) for item in schema["intents"]]
    new_intents = set(all_intents) - old_intents
    if not old_intents or not new_intents:
        raise RuntimeError("Continual snapshot needs non-empty old and new label sets")
    training_rows = [
        *_load_jsonl(SNAPSHOT_DIR / "train.jsonl"),
        *_load_jsonl(SNAPSHOT_DIR / "replay.jsonl"),
    ]
    validation_rows = _load_jsonl(SNAPSHOT_DIR / "validation.jsonl")
    model_id = CONFIG["model"]["id"]
    revision = CONFIG["model"]["revision"]
    max_length = int(CONFIG["model"]["max_length"])
    system_prompt = (
        "You are an intent classification model. Given one user utterance, predict its "
        "canonical intent label. Return exactly one label. If the utterance is out of "
        "scope, return oos. Output only the label without explanation or punctuation."
    )
    tokenizer = AutoTokenizer.from_pretrained(parent_adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def messages(text: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Classify the intent of the following utterance:\n{text.strip()}",
            },
        ]

    def format_row(row: dict[str, Any]) -> dict[str, Any]:
        prompt = messages(str(row["text"]))
        prompt_ids = tokenizer.apply_chat_template(
            prompt, tokenize=True, add_generation_prompt=True
        )
        full_ids = tokenizer.apply_chat_template(
            [*prompt, {"role": "assistant", "content": str(row["label"])}],
            tokenize=True,
            add_generation_prompt=False,
        )
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError("Chat template prefix mismatch")
        if len(prompt_ids) >= min(len(full_ids), max_length):
            raise RuntimeError(f"Assistant label truncated for {row['sample_id']}")
        return {
            "input_ids": full_ids,
            "response_start": len(prompt_ids),
            "label_name": str(row["label"]),
        }

    class IntentDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.rows = [format_row(row) for row in rows]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return self.rows[index]

    class CompletionOnlyCollator:
        def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
            length = min(max(len(row["input_ids"]) for row in examples), max_length)
            input_ids = torch.full(
                (len(examples), length), tokenizer.pad_token_id, dtype=torch.long
            )
            attention = torch.zeros((len(examples), length), dtype=torch.long)
            labels = torch.full((len(examples), length), -100, dtype=torch.long)
            for index, row in enumerate(examples):
                ids = list(row["input_ids"][:max_length])
                start = int(row["response_start"])
                values = torch.tensor(ids, dtype=torch.long)
                input_ids[index, : len(ids)] = values
                attention[index, : len(ids)] = 1
                labels[index, start : len(ids)] = values[start:]
            return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}

    train_dataset = IntentDataset(training_rows)
    validation_dataset = IntentDataset(validation_rows)
    collator = CompletionOnlyCollator()
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    if is_main:
        _emit_progress(
            "load_model",
            world_size=world_size,
            train_samples=len(training_rows),
            val_samples=len(validation_rows),
            pct=14.0,
        )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quantization,
        device_map={"": local_rank},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = PeftModel.from_pretrained(base_model, parent_adapter, is_trainable=True)
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable_parameters == 0:
        raise RuntimeError("Champion adapter was loaded read-only")

    validation_groups = ["old" if row["label"] in old_intents else "new" for row in validation_rows]

    evaluation_labels = [*all_intents, "oos", "__invalid__"]
    label_to_id = {label: index for index, label in enumerate(evaluation_labels)}

    def decode_predictions(prediction_ids: Any, label_ids: Any) -> list[str]:
        return [evaluation_labels[int(row[0])] for row in prediction_ids]

    dummy = messages("x")
    prompt_ids = tokenizer.apply_chat_template(dummy, tokenize=True, add_generation_prompt=True)
    sequences = []
    for label in all_intents:
        full = tokenizer.apply_chat_template(
            [*dummy, {"role": "assistant", "content": label}],
            tokenize=True, add_generation_prompt=False,
        )
        if full[:len(prompt_ids)] != prompt_ids:
            raise RuntimeError("Cannot construct constrained label tokens")
        suffix = full[len(prompt_ids):]
        if tokenizer.eos_token_id in suffix:
            suffix = suffix[:suffix.index(tokenizer.eos_token_id) + 1]
        sequences.append(tuple(suffix))

    class GenerativeValidationTrainer(Trainer):
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            # Remove every target token before generation; teacher-forced token
            # accuracy is not intent classification accuracy.
            inputs = self._prepare_inputs(inputs)
            prompts = []
            targets = []
            for ids, mask, target in zip(inputs["input_ids"], inputs["attention_mask"],
                                         inputs["labels"], strict=True):
                active = torch.nonzero(target != -100).flatten()
                if not len(active):
                    raise RuntimeError("Validation example has no target tokens")
                start = int(active[0])
                prompts.append(ids[:start][mask[:start].bool()].tolist())
                label = tokenizer.decode(target[active].tolist(), skip_special_tokens=True).strip()
                targets.append(label_to_id.get(label, label_to_id["__invalid__"]))
            width = max(len(prompt) for prompt in prompts)
            ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(prompt)) + prompt
                                for prompt in prompts], device=device)
            masks = torch.tensor([[0] * (width - len(prompt)) + [1] * len(prompt)
                                  for prompt in prompts], device=device)

            def constraint(_batch_id, generated):
                prefix = tuple(generated[width:].tolist())
                return sorted({sequence[len(prefix)] for sequence in sequences
                               if len(sequence) > len(prefix)
                               and sequence[:len(prefix)] == prefix}) or [tokenizer.eos_token_id]

            with torch.inference_mode():
                generated = self.accelerator.unwrap_model(model).generate(
                    input_ids=ids, attention_mask=masks, do_sample=False,
                    max_new_tokens=max(map(len, sequences)), prefix_allowed_tokens_fn=constraint,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            decoded = tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
            predictions = [label_to_id.get(value.strip(), label_to_id["__invalid__"])
                           for value in decoded]
            return (None, torch.tensor(predictions, device=device)[:, None],
                    torch.tensor(targets, device=device)[:, None])

    def macro_f1(true_labels: list[str], predicted_labels: list[str]) -> float:
        scores = []
        for label in sorted(set(true_labels)):
            tp = sum(t == label and p == label for t, p in zip(true_labels, predicted_labels))
            fp = sum(t != label and p == label for t, p in zip(true_labels, predicted_labels))
            fn = sum(t == label and p != label for t, p in zip(true_labels, predicted_labels))
            denominator = 2 * tp + fp + fn
            scores.append(2 * tp / denominator if denominator else 0.0)
        return sum(scores) / len(scores)

    def compute_metrics(evaluation: EvalPrediction) -> dict[str, float]:
        predicted_labels = decode_predictions(evaluation.predictions, evaluation.label_ids)
        true_labels = [str(row["label"]) for row in validation_rows]
        old_indices = [index for index, group in enumerate(validation_groups) if group == "old"]
        new_indices = [index for index, group in enumerate(validation_groups) if group == "new"]
        old_f1 = macro_f1(
            [true_labels[index] for index in old_indices],
            [predicted_labels[index] for index in old_indices],
        )
        new_f1 = macro_f1(
            [true_labels[index] for index in new_indices],
            [predicted_labels[index] for index in new_indices],
        )
        harmonic = 2 * old_f1 * new_f1 / (old_f1 + new_f1) if old_f1 + new_f1 else 0.0
        rules = CONFIG["checkpoint_selection"]
        feasible = old_f1 >= float(rules["old_macro_f1_floor"]) and new_f1 >= float(
            rules["new_macro_f1_floor"]
        )
        return {
            "old_macro_f1": old_f1,
            "new_macro_f1": new_f1,
            "harmonic_old_new_macro_f1": harmonic,
            "checkpoint_score": harmonic if feasible else -1.0,
            "checkpoint_feasible": float(feasible),
        }

    train_config = CONFIG["training"]
    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=float(train_config["epochs"]),
        per_device_train_batch_size=int(train_config["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(train_config["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(train_config["gradient_accumulation_steps"]),
        optim="paged_adamw_8bit",
        learning_rate=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
        max_grad_norm=float(train_config["max_grad_norm"]),
        lr_scheduler_type="cosine",
        warmup_ratio=float(train_config["warmup_ratio"]),
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=int(train_config["eval_steps"]),
        save_strategy="steps",
        save_steps=int(train_config["eval_steps"]),
        save_total_limit=3,
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_checkpoint_score",
        greater_is_better=True,
        logging_steps=int(train_config.get("logging_steps", 20)),
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        seed=seed,
        data_seed=seed,
    )

    class _ProgressReporterCallback(TrainerCallback):
        def __init__(self) -> None:
            self._t0 = time.time()

        def on_train_begin(self, args, state, control, **kwargs):
            self._t0 = time.time()
            if is_main:
                _emit_progress(
                    "train_start",
                    max_steps=int(state.max_steps),
                    total_epochs=float(args.num_train_epochs),
                    world_size=world_size,
                    pct=18.0,
                )

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not is_main or not logs:
                return
            elapsed = max(0.1, time.time() - self._t0)
            step = int(state.global_step)
            max_steps = max(1, int(state.max_steps))
            frac = min(1.0, step / max_steps)
            eta_s = (elapsed / frac - elapsed) if frac > 0.02 else None
            pct = 18.0 + frac * 72.0
            if "eval_old_macro_f1" in logs:
                _emit_progress(
                    "eval_checkpoint",
                    step=step,
                    max_steps=max_steps,
                    epoch=round(float(logs.get("epoch", 0.0)), 3),
                    total_epochs=float(args.num_train_epochs),
                    old_f1=round(float(logs.get("eval_old_macro_f1", 0.0)), 4),
                    new_f1=round(float(logs.get("eval_new_macro_f1", 0.0)), 4),
                    harmonic_f1=round(float(logs.get("eval_harmonic_old_new_macro_f1", 0.0)), 4),
                    elapsed_s=round(elapsed, 1),
                    eta_s=round(eta_s, 1) if eta_s is not None else None,
                    world_size=world_size,
                    pct=round(pct, 1),
                )
            elif "loss" in logs:
                _emit_progress(
                    "train_step",
                    step=step,
                    max_steps=max_steps,
                    epoch=round(float(logs.get("epoch", 0.0)), 3),
                    total_epochs=float(args.num_train_epochs),
                    loss=round(float(logs["loss"]), 4),
                    elapsed_s=round(elapsed, 1),
                    eta_s=round(eta_s, 1) if eta_s is not None else None,
                    world_size=world_size,
                    pct=round(pct, 1),
                )

        def on_train_end(self, args, state, control, **kwargs):
            if is_main:
                _emit_progress(
                    "final_predict",
                    step=int(state.global_step),
                    max_steps=int(state.max_steps),
                    elapsed_s=round(time.time() - self._t0, 1),
                    world_size=world_size,
                    pct=91.0,
                )

    trainer = GenerativeValidationTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=int(
                    CONFIG["checkpoint_selection"]["early_stopping_patience"]
                ),
                early_stopping_threshold=0.001,
            ),
            _ProgressReporterCallback(),
        ],
    )

    def distributed_max(value: float) -> float:
        if world_size == 1 or not dist.is_initialized():
            return float(value)
        tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return float(tensor.item())

    trainer.accelerator.wait_for_everyone()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(local_rank)
    started = time.time()
    train_result = trainer.train()
    training_time = distributed_max(time.time() - started)
    peak_vram = distributed_max(torch.cuda.max_memory_reserved(local_rank) / 1024**3)
    validation_output = trainer.predict(validation_dataset)
    final_metrics = compute_metrics(
        EvalPrediction(
            predictions=validation_output.predictions,
            label_ids=validation_output.label_ids,
        )
    )
    adapter_dir = BUNDLE_DIR / "adapter"
    trainer.save_model(adapter_dir)
    trainer.accelerator.wait_for_everyone()
    if is_main:
        tokenizer.save_pretrained(adapter_dir)
        predictions = decode_predictions(validation_output.predictions, validation_output.label_ids)
        prediction_rows = [
            {
                "sample_id": row["sample_id"],
                "true_label": row["label"],
                "predicted_label": predicted,
                "slice": group,
            }
            for row, predicted, group in zip(
                validation_rows, predictions, validation_groups, strict=True
            )
        ]
        old_f1 = float(final_metrics["old_macro_f1"])
        new_f1 = float(final_metrics["new_macro_f1"])
        harmonic = float(final_metrics["harmonic_old_new_macro_f1"])
        parent_old_f1 = parent.get("validation_old_macro_f1")
        metrics = {
            "macro_f1": macro_f1([str(row["label"]) for row in validation_rows], predictions),
            "old_intent_f1": old_f1,
            "new_intent_f1": new_f1,
            "harmonic_f1": harmonic,
            "forgetting": (
                max(0.0, float(parent_old_f1) - old_f1) if parent_old_f1 is not None else 0.0
            ),
            "training_time_sec": training_time,
        }
        manifest = {
            "run_id": CONFIG["run"]["run_id"],
            "base_model": model_id,
            "base_model_requested_revision": revision,
            "base_model_resolved_revision": revision,
            "parent_model": parent["model_version"],
            "model_version": parent["candidate_version"],
            "data_version": parent["data_version"],
            "schema_version": schema["schema_version"],
            "strategy": "QLORA_CONTINUAL",
            "serving_mode": "generative_label",
            "replay_version": parent["replay_version"],
            "parent_adapter_sha256": CONFIG["parent_artifact"]["adapter_model_sha256"],
            "initialized_from_champion_adapter": True,
            "old_intent_count": len(old_intents),
            "new_intent_count": len(new_intents),
            "training_samples": len(training_rows),
            "validation_samples": len(validation_rows),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_checkpoint_score": trainer.state.best_metric,
            "checkpoint_selection": CONFIG["checkpoint_selection"],
            "validation_prediction_mode": "prompt_only_constrained_generation",
            "eval_steps": CONFIG["training"]["eval_steps"],
            "training_policy_sha256": CONFIG["training_policy_sha256"],
            "promotion_evaluation_performed": False,
            "forgetting_status": "measured_on_validation" if parent_old_f1 is not None
            else "pending_paired_parent_comparison",
            "ood_metrics_status": "pending_frozen_promotion_evaluation",
            "trainable_parameters": trainable_parameters,
            "peak_reserved_vram_gb_max_per_gpu": peak_vram,
            "world_size": world_size,
        }
        BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
        _write_json(BUNDLE_DIR / "metrics.json", metrics)
        _write_json(BUNDLE_DIR / "training_manifest.json", manifest)
        _write_json(BUNDLE_DIR / "label_schema.json", schema)
        _write_json(BUNDLE_DIR / "train_metrics.json", train_result.metrics)
        pd.DataFrame(prediction_rows).to_parquet(BUNDLE_DIR / "predictions.parquet", index=False)
        _emit_progress(
            "done",
            world_size=world_size,
            training_time_sec=round(training_time, 1),
            peak_vram_gb=round(peak_vram, 2),
            old_intent_f1=round(old_f1, 4),
            new_intent_f1=round(new_f1, 4),
            harmonic_f1=round(harmonic, 4),
            pct=100.0,
        )
        print(json.dumps({"bundle": str(BUNDLE_DIR), "metrics": metrics}, indent=2), flush=True)
    trainer.accelerator.wait_for_everyone()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        _worker()
        return
    _emit_progress("materialize_snapshot", pct=2.0)
    _materialize_snapshot()
    _emit_progress("install_deps", pct=5.0)
    _install_dependencies()
    _launch_workers()


if __name__ == "__main__":
    main()
