"""Kaggle entrypoint for the Stage-0 Qwen3-4B QLoRA experiment.

This file is rendered by ``pipelines.run_kaggle_qwen3_v0`` before upload.  The
rendered job is self-contained: it downloads the pinned official CLINC150
source, reconstructs the repository's Stage-0 split, trains on Kaggle GPU(s),
evaluates constrained label generation, and writes a portable adapter bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

CONFIG = json.loads(r'''__INTENT_MLOPS_V0_CONFIG_JSON__''')
WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
TEMP_DIR = Path(os.environ.get("KAGGLE_TEMP_DIR", "/kaggle/temp"))
INPUT_DIR = WORKING_DIR / "qwen3_v0_90_inputs"
BUNDLE_DIR = WORKING_DIR / "qwen3_v0_90_bundle"
CHECKPOINT_DIR = TEMP_DIR / "qwen3_v0_90_checkpoints"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "intent-mlops-v0/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())


def _install_training_dependencies() -> None:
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


def _prepare_stage0_inputs() -> None:
    """Reproduce the checked-in Stage-0 train split and build untouched eval splits."""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_path = INPUT_DIR / "data_full.json"
    domains_path = INPUT_DIR / "domains.json"
    _download(CONFIG["data"]["source_url"], source_path)
    _download(CONFIG["data"]["domains_url"], domains_path)

    expected_source_hashes = CONFIG["data"]["source_sha256"]
    observed_source_hashes = {
        "data_full.json": _sha256(source_path),
        "domains.json": _sha256(domains_path),
    }
    if observed_source_hashes != expected_source_hashes:
        raise RuntimeError(
            "Official CLINC150 source hash mismatch: "
            f"expected={expected_source_hashes}, observed={observed_source_hashes}"
        )

    source = _load_json(source_path)
    domains = _load_json(domains_path)
    label_to_domain = {
        label: domain for domain, labels in domains.items() for label in labels
    }
    known_intents = set(CONFIG["data"]["known_intents"])
    if len(known_intents) != 90:
        raise RuntimeError(f"Stage 0 must contain exactly 90 intents, got {len(known_intents)}")

    per_intent: dict[str, list[dict[str, str]]] = defaultdict(list)
    for index, (text, label) in enumerate(source["train"]):
        per_intent[label].append(
            {
                "source_sample_id": f"clinc_train_{index:05d}",
                "text": text,
                "label": label,
                "domain": label_to_domain[label],
            }
        )
    oos_rows = [
        {
            "source_sample_id": f"clinc_oos_train_{index:03d}",
            "text": text,
            "label": label,
            "domain": "out_of_scope",
        }
        for index, (text, label) in enumerate(source["oos_train"])
    ]

    rng = random.Random(int(CONFIG["training"]["seed"]))
    for rows in per_intent.values():
        rng.shuffle(rows)
    rng.shuffle(oos_rows)

    train_rows: list[dict[str, Any]] = []
    for label in sorted(known_intents):
        train_rows.extend(per_intent[label][:80])
    train_rows.extend(oos_rows[:25])
    rng.shuffle(train_rows)
    train_path = INPUT_DIR / "train.jsonl"
    _write_jsonl(train_path, train_rows)
    observed_train_hash = _sha256(train_path)
    expected_train_hash = CONFIG["data"]["stage0_train_sha256"]
    if observed_train_hash != expected_train_hash:
        raise RuntimeError(
            "Stage-0 train split does not match the local MLOps artifact: "
            f"expected={expected_train_hash}, observed={observed_train_hash}"
        )

    validation_rows = [
        {
            "source_sample_id": f"clinc_val_{index:05d}",
            "text": text,
            "label": label,
            "domain": label_to_domain[label],
        }
        for index, (text, label) in enumerate(source["val"])
        if label in known_intents
    ]
    validation_rows.extend(
        {
            "source_sample_id": f"clinc_oos_val_{index:03d}",
            "text": text,
            "label": "oos",
            "domain": "out_of_scope",
        }
        for index, (text, _label) in enumerate(source["oos_val"])
    )
    _write_jsonl(INPUT_DIR / "validation.jsonl", validation_rows)

    test_rows: list[dict[str, Any]] = []
    for index, (text, label) in enumerate(source["test"]):
        is_known = label in known_intents
        test_rows.append(
            {
                "source_sample_id": f"clinc_test_{index:05d}",
                "text": text,
                "true_intent": label,
                "expected_label": label if is_known else "oos",
                "category": "known" if is_known else "future_intent",
                "origin_stage": CONFIG["data"]["intent_to_origin_stage"][label],
                "domain": label_to_domain[label],
            }
        )
    test_rows.extend(
        {
            "source_sample_id": f"clinc_oos_test_{index:04d}",
            "text": text,
            "true_intent": "oos",
            "expected_label": "oos",
            "category": "true_oos",
            "origin_stage": "oos",
            "domain": "out_of_scope",
        }
        for index, (text, _label) in enumerate(source["oos_test"])
    )
    _write_jsonl(INPUT_DIR / "test.jsonl", test_rows)
    _write_json(INPUT_DIR / "resolved_config.json", CONFIG)

    counts = {
        "train": len(train_rows),
        "validation": len(validation_rows),
        "test": len(test_rows),
        "known_intents": len(known_intents),
        "future_intents": len(CONFIG["data"]["intent_to_origin_stage"]) - len(known_intents),
        "train_oos": sum(row["label"] == "oos" for row in train_rows),
    }
    expected_counts = {
        "train": 7_225,
        "validation": 1_900,
        "test": 5_500,
        "known_intents": 90,
        "future_intents": 60,
        "train_oos": 25,
    }
    if counts != expected_counts:
        raise RuntimeError(f"Unexpected Stage-0 counts: {counts}")
    print(json.dumps({"prepared_stage0": counts}, indent=2))


def _launch_workers() -> None:
    import torch

    gpu_count = torch.cuda.device_count()
    if not torch.cuda.is_available() or gpu_count < 1:
        raise RuntimeError("Kaggle did not attach a CUDA GPU")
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
            "29512",
            str(Path(__file__).resolve()),
            "--worker",
        ]
    environment = os.environ.copy()
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(f"Launching training on {gpu_count} GPU(s): {' '.join(command)}")
    subprocess.check_call(command, env=environment)


def _worker() -> None:
    import gc

    import pandas as pd
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        Trainer,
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
    per_device_train_batch = int(CONFIG["training"]["per_device_train_batch_size"])
    target_effective_batch = int(CONFIG["training"]["target_effective_batch_size"])
    distributed_batch = per_device_train_batch * world_size
    if target_effective_batch % distributed_batch:
        raise RuntimeError(
            f"Target batch {target_effective_batch} is not divisible by "
            f"per-device batch {per_device_train_batch} x world size {world_size}"
        )
    gradient_accumulation = target_effective_batch // distributed_batch
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)

    model_id = CONFIG["model"]["id"]
    revision = CONFIG["model"]["revision"]
    max_length = int(CONFIG["model"]["max_length"])
    known_intents = list(CONFIG["data"]["known_intents"])
    allowed_labels = [*known_intents, "oos"]
    system_prompt = (
        "You are an intent classification model. "
        "Given one user utterance, predict its canonical intent label. "
        "Return exactly one label. "
        "If the utterance is out of scope, return oos. "
        "Output only the label without explanation, JSON, prefix, "
        "punctuation, or additional text."
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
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
        base_messages = messages(str(row["text"]))
        prompt_ids = tokenizer.apply_chat_template(
            base_messages, tokenize=True, add_generation_prompt=True
        )
        full_ids = tokenizer.apply_chat_template(
            [*base_messages, {"role": "assistant", "content": str(row["label"])}],
            tokenize=True,
            add_generation_prompt=False,
        )
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError("Assistant generation prompt is not a supervised-sequence prefix")
        if len(prompt_ids) >= min(len(full_ids), max_length):
            raise RuntimeError(f"Assistant label was truncated for {row['source_sample_id']}")
        return {
            "input_ids": full_ids,
            "response_start": len(prompt_ids),
            "label_name": row["label"],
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
            batch_length = min(max(len(row["input_ids"]) for row in examples), max_length)
            batch_size = len(examples)
            input_ids = torch.full(
                (batch_size, batch_length), tokenizer.pad_token_id, dtype=torch.long
            )
            attention_mask = torch.zeros((batch_size, batch_length), dtype=torch.long)
            labels = torch.full((batch_size, batch_length), -100, dtype=torch.long)
            for index, row in enumerate(examples):
                ids = list(row["input_ids"][:max_length])
                response_start = int(row["response_start"])
                if response_start >= len(ids):
                    raise RuntimeError(f"Assistant label truncated: {row['label_name']}")
                values = torch.tensor(ids, dtype=torch.long)
                input_ids[index, : len(ids)] = values
                attention_mask[index, : len(ids)] = 1
                labels[index, response_start : len(ids)] = values[response_start:]
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

    train_rows = _load_jsonl(INPUT_DIR / "train.jsonl")
    validation_rows = _load_jsonl(INPUT_DIR / "validation.jsonl")
    train_dataset = IntentDataset(train_rows)
    validation_dataset = IntentDataset(validation_rows)
    collator = CompletionOnlyCollator()

    sanity_batch = collator([train_dataset[0]])
    active_text = tokenizer.decode(
        sanity_batch["labels"][0][sanity_batch["labels"][0] != -100],
        skip_special_tokens=False,
    )
    if train_dataset[0]["label_name"] not in active_text or "Classify the intent" in active_text:
        raise RuntimeError("Completion-only loss mask sanity check failed")

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=CONFIG["qlora"]["quant_type"],
        bnb_4bit_use_double_quant=bool(CONFIG["qlora"]["double_quant"]),
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quantization,
        device_map={"": local_rank},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    if not bool(getattr(model, "is_loaded_in_4bit", False)):
        raise RuntimeError("The backbone was not loaded in 4-bit mode")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(CONFIG["qlora"]["rank"]),
            lora_alpha=int(CONFIG["qlora"]["alpha"]),
            lora_dropout=float(CONFIG["qlora"]["dropout"]),
            target_modules=CONFIG["qlora"]["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_parameters = sum(p.numel() for p in model.parameters())
    allocated_after_load = torch.cuda.memory_allocated(local_rank) / 1024**3
    reserved_after_load = torch.cuda.memory_reserved(local_rank) / 1024**3

    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=float(CONFIG["training"]["epochs"]),
        per_device_train_batch_size=per_device_train_batch,
        per_device_eval_batch_size=int(CONFIG["training"]["per_device_eval_batch_size"]),
        gradient_accumulation_steps=gradient_accumulation,
        optim="paged_adamw_8bit",
        learning_rate=float(CONFIG["training"]["learning_rate"]),
        weight_decay=float(CONFIG["training"]["weight_decay"]),
        max_grad_norm=float(CONFIG["training"]["max_grad_norm"]),
        lr_scheduler_type="cosine",
        warmup_ratio=float(CONFIG["training"]["warmup_ratio"]),
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=int(CONFIG["training"]["eval_steps"]),
        save_strategy="steps",
        save_steps=int(CONFIG["training"]["save_steps"]),
        save_total_limit=int(CONFIG["training"]["save_total_limit"]),
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_strategy="steps",
        logging_steps=20,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False,
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=int(CONFIG["training"]["early_stopping_patience"]),
                early_stopping_threshold=float(
                    CONFIG["training"]["early_stopping_threshold"]
                ),
            )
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
    torch.cuda.synchronize(local_rank)
    train_started = time.time()
    train_result = trainer.train()
    torch.cuda.synchronize(local_rank)
    training_time_sec = distributed_max(time.time() - train_started)
    peak_allocated = distributed_max(torch.cuda.max_memory_allocated(local_rank) / 1024**3)
    peak_reserved = distributed_max(torch.cuda.max_memory_reserved(local_rank) / 1024**3)
    allocated_after_load = distributed_max(allocated_after_load)
    reserved_after_load = distributed_max(reserved_after_load)
    final_validation = trainer.evaluate()

    adapter_dir = BUNDLE_DIR / "adapter"
    trainer.save_model(adapter_dir)
    trainer.accelerator.wait_for_everyone()
    if is_main:
        tokenizer.save_pretrained(adapter_dir)
    trainer.accelerator.wait_for_everyone()

    # Build exact candidate token sequences, including the chat-template EOS.
    dummy = messages("x")
    dummy_prompt = tokenizer.apply_chat_template(dummy, tokenize=True, add_generation_prompt=True)
    candidate_sequences: dict[str, tuple[int, ...]] = {}
    for label in allowed_labels:
        full = tokenizer.apply_chat_template(
            [*dummy, {"role": "assistant", "content": label}],
            tokenize=True,
            add_generation_prompt=False,
        )
        if full[: len(dummy_prompt)] != dummy_prompt:
            raise RuntimeError(f"Cannot construct constrained token sequence for {label}")
        suffix = full[len(dummy_prompt) :]
        if tokenizer.eos_token_id in suffix:
            suffix = suffix[: suffix.index(tokenizer.eos_token_id) + 1]
        else:
            suffix.append(tokenizer.eos_token_id)
        candidate_sequences[label] = tuple(suffix)

    all_sequences = list(candidate_sequences.values())
    oos_sequence = candidate_sequences["oos"]

    def allowed_next(prefix: tuple[int, ...]) -> list[int]:
        values = {
            sequence[len(prefix)]
            for sequence in all_sequences
            if len(sequence) > len(prefix) and sequence[: len(prefix)] == prefix
        }
        return sorted(values) or [tokenizer.eos_token_id]

    def make_prefix_constraint(prompt_width: int):
        def constraint(_batch_id: int, input_ids: torch.Tensor) -> list[int]:
            prefix = tuple(int(value) for value in input_ids[prompt_width:].tolist())
            return allowed_next(prefix)

        return constraint

    def constrained_oos_probability(
        prompt_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> list[float]:
        batch_size, prompt_width = prompt_ids.shape
        forced = torch.tensor(
            oos_sequence[:-1], dtype=torch.long, device=prompt_ids.device
        ).repeat(batch_size, 1)
        forced_attention = torch.ones_like(forced)
        combined_ids = torch.cat([prompt_ids, forced], dim=1)
        combined_attention = torch.cat([attention_mask, forced_attention], dim=1)
        logits = trainer.model(
            input_ids=combined_ids,
            attention_mask=combined_attention,
            position_ids=(combined_attention.cumsum(dim=-1) - 1).clamp_min(0),
            use_cache=False,
        ).logits
        log_probabilities = torch.zeros(batch_size, device=prompt_ids.device)
        for token_index, target_token in enumerate(oos_sequence):
            candidates = allowed_next(oos_sequence[:token_index])
            branch_logits = logits[:, prompt_width - 1 + token_index, candidates]
            target_position = candidates.index(target_token)
            log_probabilities += torch.log_softmax(branch_logits.float(), dim=-1)[
                :, target_position
            ]
        return [float(math.exp(max(-60.0, value))) for value in log_probabilities.tolist()]

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    tokenizer.padding_side = "left"
    test_rows = _load_jsonl(INPUT_DIR / "test.jsonl")
    local_test_rows = test_rows[rank::world_size]
    generation_batch_size = int(CONFIG["evaluation"]["per_device_batch_size"])
    local_predictions: list[dict[str, Any]] = []
    generation_started = time.time()
    for offset in range(0, len(local_test_rows), generation_batch_size):
        batch_rows = local_test_rows[offset : offset + generation_batch_size]
        prompt_texts = [
            tokenizer.apply_chat_template(
                messages(row["text"]), tokenize=False, add_generation_prompt=True
            )
            for row in batch_rows
        ]
        encoded = tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        prompt_width = encoded.input_ids.shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max(len(sequence) for sequence in all_sequences),
                do_sample=False,
                prefix_allowed_tokens_fn=make_prefix_constraint(prompt_width),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            oos_scores = constrained_oos_probability(encoded.input_ids, encoded.attention_mask)
        completions = tokenizer.batch_decode(
            generated[:, prompt_width:], skip_special_tokens=True
        )
        for row, completion, oos_score in zip(batch_rows, completions, oos_scores, strict=True):
            predicted = completion.strip()
            valid = predicted in allowed_labels
            local_predictions.append(
                {
                    **row,
                    "predicted_label": predicted if valid else "__invalid__",
                    "is_valid_output": valid,
                    "oos_score": oos_score,
                    "rank": rank,
                }
            )
    generation_time_sec = distributed_max(time.time() - generation_started)

    parts_dir = BUNDLE_DIR / "_prediction_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(parts_dir / f"rank-{rank:02d}.jsonl", local_predictions)
    trainer.accelerator.wait_for_everyone()

    if is_main:
        predictions: list[dict[str, Any]] = []
        for part_path in sorted(parts_dir.glob("rank-*.jsonl")):
            predictions.extend(_load_jsonl(part_path))
        predictions.sort(key=lambda row: row["source_sample_id"])
        if len(predictions) != 5_500:
            raise RuntimeError(f"Expected 5,500 test predictions, got {len(predictions)}")

        def macro_f1(rows: list[dict[str, Any]], labels: list[str]) -> float:
            scores = []
            for label in labels:
                tp = sum(
                    row["expected_label"] == label and row["predicted_label"] == label
                    for row in rows
                )
                fp = sum(
                    row["expected_label"] != label and row["predicted_label"] == label
                    for row in rows
                )
                fn = sum(
                    row["expected_label"] == label and row["predicted_label"] != label
                    for row in rows
                )
                denominator = 2 * tp + fp + fn
                scores.append((2 * tp / denominator) if denominator else 0.0)
            return sum(scores) / len(scores)

        def binary_f1(rows: list[dict[str, Any]]) -> float:
            tp = sum(
                row["expected_label"] == "oos" and row["predicted_label"] == "oos"
                for row in rows
            )
            fp = sum(
                row["expected_label"] != "oos" and row["predicted_label"] == "oos"
                for row in rows
            )
            fn = sum(
                row["expected_label"] == "oos" and row["predicted_label"] != "oos"
                for row in rows
            )
            denominator = 2 * tp + fp + fn
            return (2 * tp / denominator) if denominator else 0.0

        def roc_points(rows: list[dict[str, Any]]) -> list[tuple[float, float]]:
            positives = sum(row["expected_label"] == "oos" for row in rows)
            negatives = len(rows) - positives
            grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                grouped[float(row["oos_score"])].append(row)
            tp = fp = 0
            points = [(0.0, 0.0)]
            for score in sorted(grouped, reverse=True):
                for row in grouped[score]:
                    if row["expected_label"] == "oos":
                        tp += 1
                    else:
                        fp += 1
                points.append((fp / negatives, tp / positives))
            return points

        points = roc_points(predictions)
        ood_auroc = sum(
            (right_fpr - left_fpr) * (right_tpr + left_tpr) / 2
            for (left_fpr, left_tpr), (right_fpr, right_tpr) in pairwise(points)
        )
        fpr95_candidates = [fpr for fpr, tpr in points if tpr >= 0.95]
        ood_fpr95 = min(fpr95_candidates) if fpr95_candidates else 1.0
        known_rows = [row for row in predictions if row["category"] == "known"]
        future_rows = [row for row in predictions if row["category"] == "future_intent"]
        true_oos_rows = [row for row in predictions if row["category"] == "true_oos"]
        known_macro_f1 = macro_f1(known_rows, known_intents)
        overall_macro_f1 = macro_f1(predictions, allowed_labels)
        accuracy = sum(
            row["predicted_label"] == row["expected_label"] for row in predictions
        ) / len(predictions)
        metrics = {
            # V0 has no newly promoted class. The initial 90-class score initializes both
            # old/new contract slots; later stages report the two groups separately.
            "macro_f1": overall_macro_f1,
            "old_intent_f1": known_macro_f1,
            "new_intent_f1": known_macro_f1,
            "harmonic_f1": known_macro_f1,
            "ood_auroc": ood_auroc,
            "ood_fpr95": ood_fpr95,
            "forgetting": 0.0,
            "training_time_sec": training_time_sec,
            "generation_time_sec": generation_time_sec,
            "known_macro_f1": known_macro_f1,
            "known_accuracy": sum(
                row["predicted_label"] == row["expected_label"] for row in known_rows
            )
            / len(known_rows),
            "overall_accuracy": accuracy,
            "ood_f1": binary_f1(predictions),
            "future_unknown_recall": sum(
                row["predicted_label"] == "oos" for row in future_rows
            )
            / len(future_rows),
            "true_oos_recall": sum(row["predicted_label"] == "oos" for row in true_oos_rows)
            / len(true_oos_rows),
            "invalid_output_rate": sum(not row["is_valid_output"] for row in predictions)
            / len(predictions),
            "best_eval_completion_loss": float(trainer.state.best_metric),
            "final_eval_completion_loss": float(final_validation["eval_loss"]),
        }
        model_commit = getattr(model.config, "_commit_hash", None)
        manifest = {
            "run_id": CONFIG["run"]["run_id"],
            "stage": CONFIG["run"]["stage"],
            "base_model": model_id,
            "base_model_requested_revision": revision,
            "base_model_resolved_revision": model_commit,
            "parent_model": CONFIG["run"]["parent_model"],
            "model_version": CONFIG["run"]["model_version"],
            "data_version": CONFIG["run"]["data_version"],
            "schema_version": CONFIG["data"]["schema_version"],
            "strategy": "QLORA",
            "serving_mode": "generative_label",
            "replay_version": CONFIG["run"]["replay_version"],
            "seed": seed,
            "known_intent_count": len(known_intents),
            "future_intent_count": 60,
            "training_samples": len(train_rows),
            "validation_samples": len(validation_rows),
            "test_samples": len(predictions),
            "source_sha256": CONFIG["data"]["source_sha256"],
            "stage0_train_sha256": CONFIG["data"]["stage0_train_sha256"],
            "hardware": {
                "world_size": world_size,
                "gpu_name": torch.cuda.get_device_name(0),
                "allocated_after_load_gb_max_per_gpu": allocated_after_load,
                "reserved_after_load_gb_max_per_gpu": reserved_after_load,
                "peak_allocated_gb_max_per_gpu": peak_allocated,
                "peak_reserved_gb_max_per_gpu": peak_reserved,
            },
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "gradient_accumulation_steps": gradient_accumulation,
            "effective_global_batch_size": target_effective_batch,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "library_versions": {
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "peft": __import__("peft").__version__,
                "accelerate": __import__("accelerate").__version__,
                "bitsandbytes": __import__("bitsandbytes").__version__,
            },
            "ood_score": "constrained_probability_of_oos_label_sequence",
            "v0_metric_semantics": {
                "old_intent_f1": "macro F1 over initial 90 intents",
                "new_intent_f1": "same as old_intent_f1 because V0 initializes the champion",
                "forgetting": "0.0 because V0 has no parent adapter",
            },
        }
        label_schema = {
            "schema_version": CONFIG["data"]["schema_version"],
            "stage": "stage0",
            "oos_label": "oos",
            "intents": [
                {
                    "id": index,
                    "name": label,
                    "domain": CONFIG["data"]["intent_to_domain"][label],
                }
                for index, label in enumerate(known_intents)
            ],
        }
        _write_json(BUNDLE_DIR / "metrics.json", metrics)
        _write_json(BUNDLE_DIR / "training_manifest.json", manifest)
        _write_json(BUNDLE_DIR / "label_schema.json", label_schema)
        _write_json(BUNDLE_DIR / "resolved_training_config.json", CONFIG)
        pd.DataFrame(predictions).to_parquet(BUNDLE_DIR / "predictions.parquet", index=False)
        pd.DataFrame(trainer.state.log_history).to_csv(
            BUNDLE_DIR / "training_log.csv", index=False
        )
        _write_json(BUNDLE_DIR / "train_metrics.json", train_result.metrics)
        shutil.rmtree(parts_dir)
        print(json.dumps({"bundle": str(BUNDLE_DIR), "metrics": metrics}, indent=2))
    trainer.accelerator.wait_for_everyone()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        _worker()
        return
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    _install_training_dependencies()
    _prepare_stage0_inputs()
    _launch_workers()
    if not (BUNDLE_DIR / "metrics.json").is_file():
        raise RuntimeError("Training workers finished without producing the V0 bundle")
    print(f"Kaggle V0 run complete: {BUNDLE_DIR}")


if __name__ == "__main__":
    main()
