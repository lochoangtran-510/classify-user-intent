"""Prepare only the frozen adapter, tokenizer and detector for remote inference."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.inference.batch import sha256_file


def prepare(root: Path = PROJECT_ROOT) -> Path:
    batch = root / "runtime/kaggle/qwen3-stream/qwen3_stream_bundle"
    parent = root / "runtime/kaggle/qwen3-v0-90/qwen3_v0_90_bundle"
    detector = root / "runtime/kaggle/qwen3-v0-prototype-ood/qwen3_v0_ood_calibration_bundle"
    source = json.loads((batch / "stream_manifest.json").read_text())
    expected = {
        "adapter/adapter_config.json": source["parent_artifact"]["adapter_config_sha256"],
        "adapter/adapter_model.safetensors": source["parent_artifact"]["adapter_model_sha256"],
        "label_schema.json": source["parent_artifact"]["label_schema_sha256"],
    }
    for name, digest in expected.items():
        if sha256_file(parent / name) != digest:
            raise ValueError(f"Parent artifact changed: {name}")
    for name, digest in source["frozen_detector"]["artifact_sha256"].items():
        if Path(name).name != name or sha256_file(detector / name) != digest:
            raise ValueError(f"Detector artifact changed: {name}")
    output = root / "runtime/modal/v0"
    output.mkdir(parents=True, exist_ok=True)
    adapter_files = {"adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
                     "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                     "vocab.json", "merges.txt", "chat_template.jinja"}
    (output / "adapter").mkdir(exist_ok=True)
    for name in adapter_files:
        if (parent / "adapter" / name).is_file():
            shutil.copy2(parent / "adapter" / name, output / "adapter" / name)
    shutil.copy2(parent / "label_schema.json", output / "label_schema.json")
    for name in source["frozen_detector"]["artifact_sha256"]:
        shutil.copy2(detector / name, output / name)
    files = [p for p in output.rglob("*") if p.is_file() and p.name != "serving_manifest.json"]
    # A serving package never carries the public dataset, oracle or evaluation rows.
    allowed = {f"adapter/{name}" for name in adapter_files} | {
        "label_schema.json", "prototype_detector.safetensors", "prototype_labels.json", "threshold.json"}
    if any(str(p.relative_to(output)) not in allowed for p in files):
        raise ValueError("Unexpected file in serving package")
    threshold = json.loads((output / "threshold.json").read_text())
    manifest = {
        "model_version": source["model_version"], "schema_version": source["schema_version"],
        "base_model": source["parent_artifact"]["base_model"],
        "base_model_revision": source["parent_artifact"]["base_model_revision"],
        "intent_to_domain": source["intent_to_domain"],
        "max_length": 256, "threshold": threshold["threshold"],
        "detector_name": "prototype_cosine_distance",
        "confidence_kind": "known_scope_probability",
        "source_manifest_sha256": sha256_file(batch / "stream_manifest.json"),
        "artifact_sha256": {str(p.relative_to(output)): sha256_file(p) for p in sorted(files)},
    }
    content = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (output / "serving_manifest.json").write_text(content)
    (root / "configs/modal_v0_manifest.json").write_text(content)
    return output


if __name__ == "__main__":
    print(prepare())
