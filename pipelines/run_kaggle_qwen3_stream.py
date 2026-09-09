"""Run frozen V0 + frozen prototype inference on public stream text only."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import zlib
from pathlib import Path

from intent_mlops.inference.batch import load_batch_events, public_stream, sha256_file
from pipelines.run_kaggle_qwen3_v0_eval import (
    CONFIG_SENTINEL,
    DEFAULT_PARENT_BUNDLE,
    DEFAULT_PROTOTYPE_CONFIG,
    PROJECT_ROOT,
    TEMPLATE_DIR,
    _find_kaggle_cli,
    _resolve_config,
)

DEFAULT_STREAM = PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl"
DEFAULT_DETECTOR = (
    PROJECT_ROOT / "runtime/kaggle/qwen3-v0-prototype-ood/qwen3_v0_ood_calibration_bundle"
)


def prepare_job(
    destination: Path, *, owner: str, slug: str, stream: Path = DEFAULT_STREAM,
    limit: int = 2000, parent_bundle: Path = DEFAULT_PARENT_BUNDLE,
    detector_bundle: Path = DEFAULT_DETECTOR,
) -> Path:
    if limit > 2000:
        raise ValueError("This development runner is limited to the first 2,000 Stage-1 events")
    rows = public_stream(stream, limit)
    parent_kernel = f"{owner}/qwen3-4b-qlora-v0-90"
    detector_kernel = f"{owner}/qwen3-4b-v0-prototype-ood"
    resolved = _resolve_config(DEFAULT_PROTOTYPE_CONFIG, parent_bundle, parent_kernel)
    threshold = json.loads((detector_bundle / "threshold.json").read_text())
    evaluation = json.loads((detector_bundle / "evaluation_manifest.json").read_text())
    if threshold["detector_name"] != "prototype_cosine_distance":
        raise ValueError("The selected frozen detector must be prototype cosine distance")
    if evaluation["parent_artifact"] != resolved["parent_artifact"]:
        raise ValueError("Detector was evaluated with a different V0 adapter")
    if threshold.get("selection_future_intent_samples") != 0:
        raise ValueError("Frozen threshold must exclude future labels")
    data = ("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n").encode()
    import hashlib

    resolved.update({
        "mode": "stream_inference",
        "public_stream_zlib_base64": base64.b64encode(zlib.compress(data)).decode(),
        "public_stream_sha256": hashlib.sha256(data).hexdigest(),
        "frozen_detector": {
            "kernel_ref": detector_kernel,
            "artifact_sha256": {
                name: sha256_file(detector_bundle / name) for name in (
                    "prototype_detector.safetensors", "prototype_labels.json", "threshold.json",
                )
            },
        },
    })
    # Inference must have no future label map or task-boundary metadata.
    known = resolved["data"]["known_intents"]
    resolved["data"] = {
        "known_intents": known, "schema_version": resolved["data"]["schema_version"],
        "intent_to_domain": {label: resolved["data"]["intent_to_domain"][label] for label in known},
    }
    resolved.pop("quality_gate", None)
    resolved.pop("calibration", None)
    template = (TEMPLATE_DIR / "qwen3_v0_eval.py").read_text()
    code = template.replace(CONFIG_SENTINEL, json.dumps(resolved, sort_keys=True))
    compile(code, "qwen3_stream.py", "exec")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "qwen3_stream.py").write_text(code)
    metadata = json.loads((TEMPLATE_DIR / "kernel-metadata.template.json").read_text())
    metadata.update({
        "id": f"{owner}/{slug}", "title": slug.replace("-", " ").title(),
        "code_file": "qwen3_stream.py", "kernel_sources": [parent_kernel, detector_kernel],
    })
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (destination / "resolved_config.json").write_text(json.dumps(resolved, indent=2) + "\n")
    return destination


def validate_download(output: Path, prepared: Path, stream: Path) -> dict:
    expected = json.loads((prepared / "resolved_config.json").read_text())
    bundle = output / "qwen3_stream_bundle"
    events, manifest = load_batch_events(bundle, stream)
    for key in ("parent_artifact", "frozen_detector"):
        if manifest[key] != expected[key]:
            raise ValueError(f"Downloaded stream has different lineage: {key}")
    if sha256_file(bundle / "public_stream.jsonl") != expected["public_stream_sha256"]:
        raise ValueError("Downloaded stream differs from the submitted payload")
    if sha256_file(bundle / "threshold.json") != expected["frozen_detector"]["artifact_sha256"][
        "threshold.json"
    ]:
        raise ValueError("Downloaded threshold differs from the frozen detector")
    return {"bundle": str(bundle), "sample_count": len(events), "validated": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "submit", "status", "download"])
    parser.add_argument("--owner", required=True)
    parser.add_argument("--slug", default="qwen3-4b-v0-stream-stage1")
    parser.add_argument("--stream", type=Path, default=DEFAULT_STREAM)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--prepared", type=Path,
                        default=PROJECT_ROOT / "runtime/kaggle/prepared-qwen3-stream")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "runtime/kaggle/qwen3-stream")
    args = parser.parse_args()
    if args.action in {"prepare", "submit"}:
        prepare_job(args.prepared, owner=args.owner, slug=args.slug, stream=args.stream,
                    limit=args.limit)
        print(f"Prepared public-only stream job: {args.prepared}")
    if args.action == "prepare":
        return
    cli = _find_kaggle_cli()
    if cli is None:
        raise RuntimeError("Kaggle CLI is not installed")
    ref = f"{args.owner}/{args.slug}"
    if args.action == "submit":
        command = [cli, "kernels", "push", "-p", str(args.prepared),
                   "--accelerator", "NvidiaTeslaT4"]
    elif args.action == "status":
        command = [cli, "kernels", "status", ref]
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        command = [cli, "kernels", "output", ref, "-p", str(args.output)]
    subprocess.run(command, check=True)
    if args.action == "download":
        print(json.dumps(validate_download(args.output, args.prepared, args.stream), indent=2))


if __name__ == "__main__":
    main()
