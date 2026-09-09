"""Private Kaggle smoke test for the base Qwen3-4B model (no adapter)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B"
OUTPUT_PATH = Path("qwen3_smoke_result.json")


def main() -> None:
    # Qwen3 support starts with Transformers 4.51.  Kaggle needs Internet enabled
    # once to install/update this runtime and fetch the public model weights.
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "transformers>=4.51.0",
            "accelerate>=1.6.0",
        ]
    )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu_summary = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
    )
    gpus = [line for line in gpu_summary.stdout.splitlines() if line.strip()]
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle did not attach a CUDA GPU to this run")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    messages = [
        {
            "role": "system",
            "content": "Answer briefly and return only the requested intent name.",
        },
        {
            "role": "user",
            "content": "Classify this request: I want to know my card balance. /no_think",
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    generated = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    completion = tokenizer.batch_decode(
        generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )[0].strip()

    OUTPUT_PATH.write_text(
        json.dumps(
            {
                "status": "ok",
                "base_model": MODEL_ID,
                "adapter_used": False,
                "gpu_count": torch.cuda.device_count(),
                "gpus_reported_by_nvidia_smi": gpus,
                "completion": completion,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(OUTPUT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
