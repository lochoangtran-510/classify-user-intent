"""Self-contained private GPU suite; rendered and locked before upload."""

import argparse
import base64
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

# Replaced with a dependency-free helper module before upload.
exec(__EPISODE_VALIDATION_SOURCE__)  # noqa: S102, F821

CONFIG = json.loads(r"""__INTENT_EXCLUSION_CONFIG__""")
OUT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")) / "intent_exclusion"

SYSTEMS = {
    "stage0": (
        "You are an intent classification model. "
        "Given one user utterance, predict its canonical intent label. "
        "Return exactly one label. "
        "If the utterance is out of scope, return oos. "
        "Output only the label without explanation, JSON, prefix, "
        "punctuation, or additional text."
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
    return expand_payload(json.loads(raw))  # noqa: F821


def messages(text, stage="stage0"):
    return [
        {"role": "system", "content": SYSTEMS[stage]},
        {
            "role": "user",
            "content": f"Classify the intent of the following utterance:\n{text.strip()}",
        },
    ]


def backbone(device):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["model"]["id"],
        revision=CONFIG["model"]["revision"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
        device_map={"": device},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    if not model.is_loaded_in_4bit:
        raise RuntimeError("Backbone must be loaded in 4-bit mode")
    if model.config._commit_hash != CONFIG["model"]["revision"]:
        raise RuntimeError("Backbone resolved revision mismatch")
    return model


def train(name, stage):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    data = payload()
    episode = next(e for e in data["episodes"] if e["name"] == name)
    counts = validate_episode(episode, data["evaluation"])  # noqa: F821
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    set_seed(CONFIG["seed"])
    root = OUT / name
    root.mkdir(parents=True, exist_ok=True)
    destination = root / stage
    if (destination / "training_manifest.json").exists():
        raise ValueError("Refuse to overwrite completed training")
    tokenizer = AutoTokenizer.from_pretrained(
        CONFIG["model"]["id"],
        revision=CONFIG["model"]["revision"],
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    maximum = CONFIG["model"]["max_length"]

    class Rows(Dataset):
        def __init__(self):
            self.rows = []
            for row in episode[stage]:
                prompt = messages(row["text"], stage)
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
                self.rows.append((full[:maximum], len(start)))

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    def collate(rows):
        width = max(len(ids) for ids, _ in rows)
        ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(ids)
        targets = torch.full_like(ids, -100)
        for i, (tokens, start) in enumerate(rows):
            values = torch.tensor(tokens, dtype=torch.long)
            ids[i, : len(tokens)] = values
            attention[i, : len(tokens)] = 1
            targets[i, start : len(tokens)] = values[start:]
        return {"input_ids": ids, "attention_mask": attention, "labels": targets}

    model = backbone(local_rank)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    parent_hash = None
    if stage == "stage0":
        q = CONFIG["qlora"]
        model = get_peft_model(
            model,
            LoraConfig(
                r=q["rank"],
                lora_alpha=q["alpha"],
                lora_dropout=q["dropout"],
                target_modules=q["target_modules"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    else:
        parent = root / "stage0"
        manifest = json.loads((parent / "training_manifest.json").read_text())
        parent_hash = digest(parent / "adapter_model.safetensors")
        if (
            manifest["adapter_sha256"] != parent_hash
            or manifest["lock_sha256"] != CONFIG["lock_sha256"]
        ):
            raise ValueError("Episode parent lineage mismatch")
        model = PeftModel.from_pretrained(model, parent, is_trainable=True)
    hyper = CONFIG["training"]
    batch = hyper["per_device_batch_size"]
    effective = hyper["target_effective_batch_size"]
    if effective % (batch * world):
        raise ValueError("GPU count cannot preserve effective batch size")
    args = TrainingArguments(
        output_dir=f"/kaggle/temp/intent-exclusion-{name}-{stage}",
        num_train_epochs=hyper[f"{stage}_epochs"],
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=effective // (batch * world),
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
        ddp_find_unused_parameters=False,
        seed=CONFIG["seed"],
        data_seed=CONFIG["seed"],
    )
    trainer = Trainer(model=model, args=args, train_dataset=Rows(), data_collator=collate)
    started = time.monotonic()
    result = trainer.train()
    trainer.save_model(str(destination))
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(destination)
        expected = math.ceil(len(episode[stage]) / effective) * hyper[f"{stage}_epochs"]
        if trainer.state.global_step != expected:
            raise ValueError(
                f"Unexpected optimizer steps: {trainer.state.global_step} != {expected}"
            )
        write_json(
            destination / "training_manifest.json",
            {
                "episode": name,
                "stage": stage,
                "lock_sha256": CONFIG["lock_sha256"],
                "payload_sha256": CONFIG["payload_sha256"],
                "adapter_sha256": digest(destination / "adapter_model.safetensors"),
                "adapter_config_sha256": digest(destination / "adapter_config.json"),
                "parent_adapter_sha256": parent_hash,
                "initialization": "fresh_base_lora" if stage == "stage0" else "own_episode_stage0",
                "base_revision": CONFIG["model"]["revision"],
                "checkpoint_selection": CONFIG["checkpoint_selection"],
                "validation_accessed": False,
                "test_accessed": False,
                "hidden_intents": episode["hidden_intents"],
                "counts": counts[stage],
                "optimizer_steps": trainer.state.global_step,
                "world_size": world,
                "final_epoch": trainer.state.epoch,
                "training_seconds": time.monotonic() - started,
                "metrics": result.metrics,
            },
        )
    trainer.accelerator.wait_for_everyone()


def features(name):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    data = payload()
    episode = next(e for e in data["episodes"] if e["name"] == name)
    counts = validate_episode(episode, data["evaluation"])  # noqa: F821
    root = OUT / name
    adapter = root / "stage1"
    manifest = json.loads((adapter / "training_manifest.json").read_text())
    if digest(adapter / "adapter_model.safetensors") != manifest["adapter_sha256"]:
        raise ValueError("Final adapter hash mismatch")
    model = PeftModel.from_pretrained(backbone(0), adapter, is_trainable=False).eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    tokenizer.padding_side = "left"
    started = time.monotonic()

    def embed(rows):
        parts = []
        for offset in range(0, len(rows), 8):
            prompts = [
                tokenizer.apply_chat_template(
                    messages(r["text"]),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in rows[offset : offset + 8]
            ]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=CONFIG["model"]["max_length"],
            ).to("cuda:0")
            with torch.inference_mode():
                output = model(
                    **encoded, output_hidden_states=True, use_cache=False, return_dict=True
                )
                parts.append(F.normalize(output.hidden_states[-1][:, -1, :].float(), dim=-1).cpu())
            if offset % 400 == 0:
                print(f"{name}: embedded {min(offset + 8, len(rows))}/{len(rows)}", flush=True)
        return torch.cat(parts)

    train_embeddings = embed(episode["prototype"])
    prototypes = (
        torch.stack(
            [
                F.normalize(
                    train_embeddings[
                        [i for i, r in enumerate(episode["prototype"]) if r["label"] == label]
                    ].mean(dim=0),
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
    np.save(target / "distances.npy", distances)
    np.save(target / "embeddings.npy", embeddings.numpy())
    save_file(
        {"prototypes": prototypes.half().contiguous()}, str(target / "prototypes.safetensors")
    )
    write_json(target / "labels.json", episode["labels"])
    write_json(target / "event_ids.json", [row_id(r) for r in data["evaluation"]])  # noqa: F821
    names = [
        "distances.npy",
        "embeddings.npy",
        "prototypes.safetensors",
        "labels.json",
        "event_ids.json",
    ]
    write_json(
        target / "manifest.json",
        {
            "episode": name,
            "lock_sha256": CONFIG["lock_sha256"],
            "payload_sha256": CONFIG["payload_sha256"],
            "adapter_sha256": manifest["adapter_sha256"],
            "prototype_counts": counts["prototype"],
            "prototype_source": "episode_finetune_rows_only",
            "pooling": "last_prompt_token",
            "system_prompt": "stage0",
            "test_accessed": False,
            "training_performed": False,
            "extraction_seconds": time.monotonic() - started,
            "artifact_sha256": {n: digest(target / n) for n in names},
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode")
    parser.add_argument("--stage", choices=["stage0", "stage1"])
    parser.add_argument("--features", action="store_true")
    args = parser.parse_args()
    if args.stage:
        train(args.episode, args.stage)
        return
    if args.features:
        features(args.episode)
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
        raise RuntimeError("CUDA GPU required")
    OUT.mkdir(parents=True, exist_ok=False)
    write_json(OUT / "resolved_config.json", {k: v for k, v in CONFIG.items() if k != "payload"})
    script = str(Path(__file__).resolve())
    write_json(OUT / "execution.json", {"script_sha256": digest(Path(script)), "gpu_count": count})
    environment = dict(
        os.environ,
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    for episode in payload()["episodes"]:
        for stage in ("stage0", "stage1"):
            command = [sys.executable, script, "--episode", episode["name"], "--stage", stage]
            if count > 1:
                command = [
                    "accelerate",
                    "launch",
                    "--multi_gpu",
                    "--num_processes",
                    str(count),
                    "--num_machines",
                    "1",
                    "--mixed_precision",
                    "fp16",
                    "--dynamo_backend",
                    "no",
                    "--main_process_port",
                    "29512",
                    *command[1:],
                ]
            print(f"Training {episode['name']} / {stage} on {count} GPU(s)", flush=True)
            subprocess.check_call(command, env=environment)
        subprocess.check_call(
            [sys.executable, script, "--episode", episode["name"], "--features"], env=environment
        )
    write_json(
        OUT / "complete.json",
        {
            "lock_sha256": CONFIG["lock_sha256"],
            "episodes": [e["name"] for e in payload()["episodes"]],
        },
    )


if __name__ == "__main__":
    main()
