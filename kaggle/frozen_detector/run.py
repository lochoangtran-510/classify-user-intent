"""Extract known train references from locked adapters; no training or audit labels."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

CONFIG = json.loads(r"""__FROZEN_DETECTOR_CONFIG__""")
OUT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")) / "frozen_detector"
SYSTEM = (
    "You are an intent classification model. Given one user utterance, predict its canonical "
    "intent label. Return exactly one label. If the utterance is out of scope, return oos. "
    "Output only the label without explanation, JSON, prefix, punctuation, or additional text."
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def payload():
    raw = zlib.decompress(base64.b64decode(CONFIG["payload"]))
    if hashlib.sha256(raw).hexdigest() != CONFIG["payload_sha256"]:
        raise ValueError("Reference payload changed")
    return json.loads(raw)


def source_root():
    matches = [
        p.parent
        for p in Path("/kaggle/input").rglob("complete.json")
        if digest(p) == CONFIG["parent_complete_sha256"]
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one immutable parent suite, found {len(matches)}")
    return matches[0]


def extract(name):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    source = source_root() / name
    expected = CONFIG["parent_files"][name]
    for relative, sha in expected.items():
        if digest(source / relative) != sha:
            raise ValueError(f"Parent artifact changed: {name}/{relative}")
    data = payload()
    hidden = set(data["hidden_intents"][name])
    rows = [r for r in data["reference"] if r["label"] not in hidden]
    counts = {label: sum(r["label"] == label for r in rows) for label in data["labels"][name]}
    if counts != CONFIG["reference_counts"][name]:
        raise ValueError("Reference corpus count mismatch")
    if any(r["label"] == "oos" or r["label"] in hidden for r in rows):
        raise ValueError("Forbidden reference label")
    adapter = source / "stage1"
    base = CONFIG["model"]
    torch.cuda.set_device(0)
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
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    tokenizer.padding_side = "left"
    started = time.monotonic()
    parts = []
    for offset in range(0, len(rows), 8):
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": f"Classify the intent of the following utterance:\n{r['text'].strip()}",
                    },
                ],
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
            max_length=base["max_length"],
        ).to("cuda:0")
        with torch.inference_mode():
            output = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
            parts.append(F.normalize(output.hidden_states[-1][:, -1, :].float(), dim=-1).cpu())
        if offset % 400 == 0:
            print(f"{name}: references {min(offset + 8, len(rows))}/{len(rows)}", flush=True)
    embeddings = torch.cat(parts)
    prototypes = (
        torch.stack(
            [
                F.normalize(
                    embeddings[[i for i, r in enumerate(rows) if r["label"] == label]].mean(0),
                    dim=0,
                )
                for label in data["labels"][name]
            ]
        )
        .half()
        .float()
    )
    old = load_file(str(source / "features/prototypes.safetensors"))["prototypes"].float()
    prototype_error = (old - prototypes).abs().max().item()
    cached = torch.from_numpy(np.load(source / "features/embeddings.npy", allow_pickle=False))
    recomputed = (1 - (cached @ prototypes.T).clamp(-1, 1)).numpy()
    distance_error = float(
        np.max(np.abs(recomputed - np.load(source / "features/distances.npy", allow_pickle=False)))
    )
    if (
        prototype_error > CONFIG["prototype_parity_max_abs"]
        or distance_error > CONFIG["distance_parity_max_abs"]
    ):
        raise ValueError(f"Feature parity failed: {prototype_error=}, {distance_error=}")
    target = OUT / name
    target.mkdir(exist_ok=False)
    np.save(target / "reference_embeddings.npy", embeddings.numpy())
    write_json(target / "reference_ids.json", [r["source_sample_id"] for r in rows])
    write_json(target / "reference_labels.json", [r["label"] for r in rows])
    names = ["reference_embeddings.npy", "reference_ids.json", "reference_labels.json"]
    write_json(
        target / "manifest.json",
        {
            "episode": name,
            "lock_sha256": CONFIG["lock_sha256"],
            "payload_sha256": CONFIG["payload_sha256"],
            "parent_lock_sha256": CONFIG["parent_lock_sha256"],
            "adapter_sha256": expected["stage1/adapter_model.safetensors"],
            "parent_files": expected,
            "reference_counts": counts,
            "pooling": "last_prompt_token",
            "system_prompt": "stage0",
            "training_performed": False,
            "test_accessed": False,
            "evaluation_inference_performed": False,
            "audit_labels_accessed": False,
            "prototype_parity_max_abs": prototype_error,
            "distance_parity_max_abs": distance_error,
            "extraction_seconds": time.monotonic() - started,
            "artifact_sha256": {n: digest(target / n) for n in names},
        },
    )
    print(
        f"{name}: complete, prototype error {prototype_error}, distance error {distance_error}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode")
    args = parser.parse_args()
    if args.episode:
        extract(args.episode)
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
        raise ValueError("CUDA required for reference inference")
    OUT.mkdir(parents=True, exist_ok=False)
    script = str(Path(__file__).resolve())
    write_json(OUT / "execution.json", {"script_sha256": digest(Path(script)), "gpu_count": count})
    names = CONFIG["episodes"]
    # Independent processes, one frozen model per GPU; never distributed training.
    for start in range(0, len(names), count):
        children = []
        for gpu, name in enumerate(names[start : start + count]):
            environment = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                TOKENIZERS_PARALLELISM="false",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            )
            children.append(
                subprocess.Popen(
                    [sys.executable, script, "--episode", name],
                    env=environment,
                )
            )
        codes = [child.wait() for child in children]
        if any(codes):
            raise RuntimeError(f"Extraction failed: {codes}")
    write_json(
        OUT / "complete.json",
        {
            "lock_sha256": CONFIG["lock_sha256"],
            "episodes": names,
        },
    )


if __name__ == "__main__":
    main()
