"""CPU embeddings computed only when a public request window has arrived."""
import importlib.metadata
import json
from pathlib import Path

from intent_mlops.inference.batch import sha256_file


class OnlineReviewEncoder:
    def __init__(self, directory: Path):
        from fastembed import TextEmbedding

        manifest = json.loads((directory / "manifest.json").read_text())
        cache = directory / "model-cache"
        for name, expected in manifest["model_files_sha256"].items():
            if sha256_file(cache / name) != expected:
                raise ValueError("Review encoder model hash mismatch")
        self.model = TextEmbedding(
            model_name=manifest["model"], cache_dir=str(cache), threads=2,
            providers=["CPUExecutionProvider"], local_files_only=True,
        )
        self.metadata = {
            "model": manifest["model"], "model_files_sha256": manifest["model_files_sha256"],
            "provider": "CPUExecutionProvider", "embedding_mode": "arrived_window",
            "precomputed_vectors_used": False, "oracle_accessed": False,
            "packages": {name: importlib.metadata.version(name)
                         for name in ("fastembed", "onnxruntime", "numpy", "scikit-learn")},
        }

    def __call__(self, public_rows):
        import numpy as np

        vectors = np.asarray(list(self.model.embed(
            [row["text"] for row in public_rows], batch_size=64)), dtype=np.float32)
        if vectors.shape != (len(public_rows), 384) or not np.isfinite(vectors).all():
            raise ValueError("Invalid review embeddings")
        return dict(zip([r["event_id"] for r in public_rows], vectors, strict=True))
