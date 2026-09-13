"""Encode only the public Stage-1 prefix once, on CPU; no oracle or model predictions."""

import argparse
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.inference.batch import public_stream, sha256_file
from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.simulation.batch_replay import write_json


def main():
    import numpy as np
    from fastembed import TextEmbedding

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runtime/review-embeddings")
    args = parser.parse_args()
    output = args.output
    if (output / "manifest.json").exists():
        raise ValueError("Embeddings already exist; reuse them or choose a new output")
    stream = PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl"
    public = public_stream(stream, 2000)
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "model-cache"
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    started = perf_counter()
    model = TextEmbedding(
        model_name=model_name, cache_dir=str(cache), threads=2, providers=["CPUExecutionProvider"]
    )
    vectors = np.array(
        list(model.embed([r["text"] for r in public], batch_size=64)), dtype=np.float32
    )
    assert vectors.shape == (2000, 384) and np.isfinite(vectors).all()
    np.save(output / "embeddings.npy", vectors)
    write_json(output / "event_ids.json", [r["event_id"] for r in public])
    manifest = {
        "model": model_name,
        "sample_count": len(public),
        "dimension": 384,
        "public_prefix_sha256": canonical_sha256(public),
        "oracle_accessed": False,
        "fit_on_stream": False,
        "provider": "CPUExecutionProvider",
        "elapsed_seconds": perf_counter() - started,
        "packages": {
            n: importlib.metadata.version(n)
            for n in ("fastembed", "onnxruntime", "tokenizers", "numpy")
        },
        "artifact_sha256": {
            n: sha256_file(output / n) for n in ("embeddings.npy", "event_ids.json")
        },
        "model_files_sha256": {
            str(p.relative_to(cache)): sha256_file(p)
            for p in cache.rglob("*")
            if p.is_file() and p.suffix in (".onnx", ".json", ".txt")
        },
    }
    write_json(output / "manifest.json", manifest)
    print(
        json.dumps(
            {
                k: v
                for k, v in manifest.items()
                if k not in ("model_files_sha256", "artifact_sha256")
            }
        )
    )


if __name__ == "__main__":
    main()
