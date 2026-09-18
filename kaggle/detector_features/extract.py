"""Extract validation-to-prototype distances only; no training, test or generation."""

import base64
import hashlib
import json
import subprocess
import sys
import time
import zlib
from pathlib import Path

CONFIG = json.loads(r"""__FEATURE_CONFIG__""")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find(name, expected):
    matches = [p for p in Path("/kaggle/input").rglob(name) if digest(p) == expected]
    if not matches:
        raise RuntimeError(f"Missing pinned artifact: {name}")
    return matches[0]


def main():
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
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = json.loads(zlib.decompress(base64.b64decode(CONFIG["public_rows"])))
    adapter = find("adapter_model.safetensors", CONFIG["adapter_sha256"]).parent
    assert digest(adapter / "adapter_config.json") == CONFIG["adapter_config_sha256"]
    assert digest(adapter.parent / "training_manifest.json") == CONFIG["training_manifest_sha256"]
    prototype = find("prototype_detector.safetensors", CONFIG["prototype_sha256"])
    assert digest(prototype.parent / "prototype_labels.json") == CONFIG["prototype_labels_sha256"]
    labels = json.loads((prototype.parent / "prototype_labels.json").read_text())["labels"]
    assert labels == CONFIG["labels"]
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["base_model"],
        revision=CONFIG["revision"],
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
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    prototypes = load_file(str(prototype))["prototypes"].to("cuda:0", dtype=torch.float32)
    system = (
        "You are an intent classification model. "
        "Given one user utterance, predict its canonical intent label. "
        "Return exactly one label. "
        "If the utterance is out of scope, return oos. "
        "Output only the label without explanation, JSON, prefix, "
        "punctuation, or additional text."
    )
    matrices = []
    started = time.monotonic()
    for offset in range(0, len(rows), 8):
        batch = rows[offset : offset + 8]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": f"Classify the intent of the following utterance:\n{r['text'].strip()}",
                    },
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=CONFIG["max_length"],
        ).to("cuda:0")
        with torch.inference_mode():
            output = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
            embeddings = F.normalize(output.hidden_states[-1][:, -1, :].float(), dim=-1)
            matrices.append((1 - (embeddings @ prototypes.T).clamp(-1, 1)).cpu().numpy())
        if offset % 400 == 0:
            print(f"Encoded {min(offset + 8, len(rows))}/{len(rows)}", flush=True)
    out = Path("/kaggle/working/detector_features")
    out.mkdir()
    distances = np.concatenate(matrices).astype("float32")
    assert distances.shape == (len(rows), len(labels)) and np.isfinite(distances).all()
    np.save(out / "distances.npy", distances)
    (out / "event_ids.json").write_text(json.dumps([r["source_sample_id"] for r in rows]))
    (out / "labels.json").write_text(json.dumps(labels))
    metadata = {k: v for k, v in CONFIG.items() if k != "public_rows"}
    metadata.update(
        training_performed=False,
        gradient_updates=0,
        test_accessed=False,
        extraction_seconds=time.monotonic() - started,
        artifact_sha256={
            n: digest(out / n) for n in ["distances.npy", "event_ids.json", "labels.json"]
        },
    )
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
