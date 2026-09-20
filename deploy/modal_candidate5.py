"""Deploy accepted candidate 5 as an authenticated Modal method; FastAPI is the local HTTP entrypoint."""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("intent-candidate5-inference")
cache = modal.Volume.from_name("intent-v0-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "transformers==4.57.1", "peft==0.18.1",
                 "accelerate==1.10.1", "bitsandbytes==0.48.2", "safetensors==0.6.2")
    .env({"HF_HOME": "/model-cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("intent_mlops")
    .add_local_dir(ROOT / "runtime/modal/candidate5", "/bundle")
)


@app.cls(image=image, gpu="T4", cpu=2, memory=8192, volumes={"/model-cache": cache},
         min_containers=0, max_containers=1, scaledown_window=60,
         timeout=120, startup_timeout=1200, retries=0)
class V0Classifier:
    @modal.enter()
    def load(self):
        from intent_mlops.inference.qwen_runtime import FrozenQwenRuntime

        self.runtime = FrozenQwenRuntime(Path("/bundle"))
        cache.commit()

    @modal.method()
    def predict(self, text: str) -> dict:
        return self.runtime.predict(text)
