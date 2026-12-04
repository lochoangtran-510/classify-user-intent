"""Prepare, submit, monitor and download a continual Qwen3 QLoRA Kaggle job."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import yaml

from intent_mlops.evaluation.promotion import DevelopmentDataGate, FrozenPromotionGate
from intent_mlops.training.contracts import (
    ContinualTrainingOutputContract,
    TrainingInputContract,
    TrainingOutputContract,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = PROJECT_ROOT / "kaggle" / "qwen3_4b_continual"
DEFAULT_PARENT_BUNDLE = PROJECT_ROOT / "runtime" / "kaggle" / "qwen3-v0-90" / "qwen3_v0_90_bundle"
DEFAULT_PREPARED = PROJECT_ROOT / "runtime" / "kaggle" / "prepared-qwen3-continual"
DEFAULT_OUTPUT = PROJECT_ROOT / "runtime" / "kaggle" / "qwen3-continual"
DEFAULT_PROMOTION_DRAFT = PROJECT_ROOT / "configs" / "promotion_policy_stage1.yaml"
CONFIG_SENTINEL = "__INTENT_MLOPS_CONTINUAL_CONFIG_JSON__"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "submit"):
        command = commands.add_parser(name)
        _common_job_args(command)
    for name in ("status", "logs", "download", "wait"):
        command = commands.add_parser(name)
        command.add_argument("--owner", required=True)
        command.add_argument("--slug", default="qwen3-4b-continual-qlora")
        command.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        if name == "wait":
            command.add_argument("--poll-seconds", type=int, default=60)
            command.add_argument("--max-wait-seconds", type=int, default=43_200)
    return parser.parse_args()


def _common_job_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--owner", required=True)
    parser.add_argument("--slug", default="qwen3-4b-continual-qlora")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--parent-bundle", type=Path, default=DEFAULT_PARENT_BUNDLE)
    parser.add_argument("--parent-kernel", required=True)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument(
        "--promotion-policy",
        type=Path,
        help="Frozen policy for confirmatory runs; omit during Stage-1 development",
    )
    parser.add_argument("--promotion-draft", type=Path, default=DEFAULT_PROMOTION_DRAFT)


def prepare_job(
    *,
    owner: str,
    slug: str,
    snapshot: Path,
    parent_bundle: Path,
    parent_kernel: str,
    destination: Path,
    promotion_policy: Path | None = None,
    promotion_draft: Path = DEFAULT_PROMOTION_DRAFT,
    require_multi_gpu: bool = False,
    logging_steps: int | None = None,
    epochs_override: int | None = None,
) -> Path:
    TrainingInputContract().validate(snapshot)
    preflight = (
        FrozenPromotionGate(promotion_policy).validate_training_input(snapshot)
        if promotion_policy is not None
        else DevelopmentDataGate(_load_yaml(promotion_draft)).validate_training_input(snapshot)
    )
    # Promoted continual champions retain their original training-only bundle;
    # promotion evidence is stored separately, not fabricated into metrics.json.
    parent_metadata = _load_json(parent_bundle / "training_manifest.json")
    contract = (ContinualTrainingOutputContract()
                if "initialized_from_champion_adapter" in parent_metadata
                else TrainingOutputContract())
    _metrics, parent_manifest = contract.validate(parent_bundle)
    snapshot_manifest = _load_json(snapshot / "promotion_data_manifest.json")
    parent_schema = _load_json(parent_bundle / "label_schema.json")
    parent_intents = [str(item["name"]) for item in parent_schema["intents"]]
    if set(parent_intents) != set(snapshot_manifest["old_intents"]):
        raise ValueError("Snapshot old labels do not match the parent champion schema")
    parent_model = _load_json(snapshot / "parent_model.json")
    if parent_model.get("model_version") != parent_manifest.get("model_version"):
        raise ValueError("Snapshot parent_model does not match the supplied champion bundle")
    adapter_dir = parent_bundle / "adapter"
    expected_adapter = parent_model.get("adapter_model_sha256")
    if expected_adapter and _sha256(adapter_dir / "adapter_model.safetensors") != expected_adapter:
        raise ValueError("Parent adapter hash differs from snapshot champion")
    training_policy = _load_yaml(snapshot / "training_config.yaml")
    hyper = training_policy["hyperparameters"]
    snapshot_files = (*TrainingInputContract.required_files, "promotion_data_manifest.json")
    payload = {name: (snapshot / name).read_text(encoding="utf-8") for name in snapshot_files}
    sample_count = sum(
        len([line for line in payload[name].splitlines() if line.strip()])
        for name in ("train.jsonl", "replay.jsonl")
    )
    # Evaluate at least once per epoch even for a small first candidate.
    eval_steps = min(100, max(1, math.ceil(
        sample_count / (2 * hyper["batch_size_per_gpu"] * hyper["gradient_accumulation_steps"])
    )))
    config = {
        "snapshot_zlib_base64": base64.b64encode(
            zlib.compress(json.dumps(payload, ensure_ascii=False).encode())
        ).decode(),
        "run": {
            "run_id": f"{snapshot_manifest['candidate_version']}-seed42",
            "candidate_version": snapshot_manifest["candidate_version"],
        },
        "model": {
            "id": parent_manifest["base_model"],
            "revision": parent_manifest.get(
                "base_model_resolved_revision", parent_manifest.get("base_model_requested_revision", "main")
            ),
            "max_length": 256,
        },
        "training": {
            "seed": 42,
            "epochs": int(epochs_override) if epochs_override is not None else hyper["epochs"],
            "learning_rate": hyper["learning_rate"],
            "weight_decay": 0.01,
            "warmup_ratio": 0.05,
            "max_grad_norm": 1.0,
            "per_device_train_batch_size": hyper["batch_size_per_gpu"],
            "per_device_eval_batch_size": hyper["batch_size_per_gpu"],
            "gradient_accumulation_steps": hyper["gradient_accumulation_steps"],
            "eval_steps": eval_steps,
            **({"require_multi_gpu": True} if require_multi_gpu else {}),
            **({"logging_steps": int(logging_steps)} if logging_steps is not None else {}),
        },
        "checkpoint_selection": training_policy["checkpoint_selection"],
        "training_policy_sha256": snapshot_manifest["training_policy_sha256"],
        "snapshot_sha256": {
            name: _sha256(snapshot / name) for name in snapshot_files
        },
        "parent_artifact": {
            "kernel_ref": parent_kernel,
            "model_version": parent_manifest["model_version"],
            "adapter_config_sha256": _sha256(adapter_dir / "adapter_config.json"),
            "adapter_model_sha256": _sha256(adapter_dir / "adapter_model.safetensors"),
        },
        "pre_training_data_gate": preflight,
    }
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_destination = destination / "snapshot"
    if snapshot_destination.exists():
        shutil.rmtree(snapshot_destination)
    snapshot_destination.mkdir()
    for name in (*TrainingInputContract.required_files, "promotion_data_manifest.json"):
        shutil.copy2(snapshot / name, snapshot_destination / name)
    template = (TEMPLATE_DIR / "qwen3_continual.py").read_text(encoding="utf-8")
    if template.count(CONFIG_SENTINEL) != 1:
        raise ValueError("Continual template must contain exactly one config sentinel")
    rendered = template.replace(
        CONFIG_SENTINEL, json.dumps(config, ensure_ascii=False, sort_keys=True)
    )
    compile(rendered, str(destination / "qwen3_continual.py"), "exec")
    (destination / "qwen3_continual.py").write_text(rendered, encoding="utf-8")
    metadata = _load_json(TEMPLATE_DIR / "kernel-metadata.template.json")
    metadata["id"] = f"{owner}/{slug}"
    metadata["title"] = slug.replace("-", " ").title()
    metadata["kernel_sources"] = [parent_kernel]
    _write_json(destination / "kernel-metadata.json", metadata)
    _write_json(destination / "resolved_config.json", config)
    return destination


def main() -> int:
    args = _parse_args()
    kaggle = _find_kaggle_cli()
    if kaggle is None:
        raise RuntimeError("Kaggle CLI is not installed in the active environment")
    reference = f"{args.owner}/{args.slug}"
    if args.action in {"prepare", "submit"}:
        destination = prepare_job(
            owner=args.owner,
            slug=args.slug,
            snapshot=args.snapshot.resolve(),
            parent_bundle=args.parent_bundle.resolve(),
            parent_kernel=args.parent_kernel,
            destination=args.prepared.resolve(),
            promotion_policy=(
                args.promotion_policy.resolve() if args.promotion_policy is not None else None
            ),
            promotion_draft=args.promotion_draft.resolve(),
        )
        if args.action == "prepare":
            print(f"Prepared continual Kaggle payload: {destination}")
            return 0
        _checked([kaggle, "kernels", "push", "-p", str(destination),
                  "--accelerator", "NvidiaTeslaT4"])
        print(f"Submitted private continual run: {reference}")
        return 0
    if args.action == "status":
        print(_checked([kaggle, "kernels", "status", reference]).strip())
        return 0
    if args.action == "logs":
        sys.stdout.write(_checked([kaggle, "kernels", "logs", reference]))
        return 0
    if args.action == "download":
        _download(kaggle, reference, args.output.resolve())
        return 0
    deadline = time.monotonic() + args.max_wait_seconds
    while time.monotonic() < deadline:
        status = _checked([kaggle, "kernels", "status", reference]).strip()
        print(status, flush=True)
        lowered = status.lower()
        if "complete" in lowered:
            _download(kaggle, reference, args.output.resolve())
            return 0
        if "error" in lowered or "cancel" in lowered:
            raise RuntimeError(f"Kaggle continual job failed: {status}")
        time.sleep(min(args.poll_seconds, 60))
    raise TimeoutError(f"Kaggle job did not finish within {args.max_wait_seconds} seconds")


def _download(kaggle: str, reference: str, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    _checked([kaggle, "kernels", "output", reference, "-p", str(output), "--force"])
    candidates = (output / "qwen3_continual_bundle", output)
    bundle = next(
        (candidate for candidate in candidates if (candidate / "training_manifest.json").is_file()),
        None,
    )
    if bundle is None:
        raise RuntimeError("Downloaded output does not contain a continual bundle")
    metrics, manifest = ContinualTrainingOutputContract().validate(bundle)
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "model_version": manifest.get("model_version"),
                "old_intent_f1": metrics["old_intent_f1"],
                "new_intent_f1": metrics["new_intent_f1"],
                "harmonic_f1": metrics["harmonic_f1"],
                "best_checkpoint": manifest.get("best_checkpoint"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return bundle


def _checked(command: list[str]) -> str:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip() or "Kaggle command failed")
    return result.stdout + result.stderr


def _find_kaggle_cli() -> str | None:
    adjacent = Path(sys.executable).with_name("kaggle")
    return str(adjacent) if adjacent.is_file() else shutil.which("kaggle")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON object expected: {path}")
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML mapping expected: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
