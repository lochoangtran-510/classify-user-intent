"""Render, submit, monitor, and download the private Kaggle V0 QLoRA job."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = PROJECT_ROOT / "kaggle" / "qwen3_4b_v0"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "qwen3_v0_90.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "runtime" / "kaggle" / "qwen3-v0-90"
CONFIG_SENTINEL = "__INTENT_MLOPS_V0_CONFIG_JSON__"


def _find_kaggle_cli() -> str | None:
    adjacent = Path(sys.executable).with_name("kaggle")
    if adjacent.is_file():
        return str(adjacent)
    return shutil.which("kaggle")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def _load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a YAML mapping: {path}")
    return value


def _resolve_stage_config(config_path: Path) -> dict[str, Any]:
    """Add the versioned split and hashes to the config embedded in the Kaggle script."""
    config = _load_config(config_path)
    staged_dir = PROJECT_ROOT / config["data"]["staged_dir"]
    manifest_path = staged_dir / "manifest.json"
    registry_path = staged_dir / "label_registry.json"
    train_path = staged_dir / "initial_train_stage0.jsonl"
    for path in (manifest_path, registry_path, train_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required staged-data artifact is missing: {path}")

    manifest = _load_json(manifest_path)
    registry = _load_json(registry_path)
    expected_artifacts = manifest["artifact_sha256"]
    observed = {
        "initial_train_stage0": _sha256(train_path),
        "label_registry": _sha256(registry_path),
    }
    for name, digest in observed.items():
        if digest != expected_artifacts[name]:
            raise ValueError(
                f"Staged-data hash mismatch for {name}: "
                f"expected={expected_artifacts[name]}, observed={digest}"
            )

    known_intents = registry["known_intents_after_stage"]["stage0"]
    if len(known_intents) != 90 or len(set(known_intents)) != 90:
        raise ValueError("Stage-0 registry must contain 90 unique intents")
    if manifest["sample_counts"]["initial_train_stage0"] != 7_225:
        raise ValueError("Stage-0 manifest must contain 7,225 training rows")

    resolved = json.loads(json.dumps(config))
    resolved_data = resolved["data"]
    resolved_data.pop("staged_dir", None)
    resolved_data.update(
        {
            "schema_version": registry["schema_version"],
            "known_intents": known_intents,
            "intent_to_domain": registry["intent_to_domain"],
            "intent_to_origin_stage": registry["intent_to_origin_stage"],
            "source_sha256": manifest["source_sha256"],
            "stage0_train_sha256": observed["initial_train_stage0"],
        }
    )
    return resolved


def prepare_job(owner: str, slug: str, destination: Path, config_path: Path) -> Path:
    """Create the exact private kernel payload that will be uploaded to Kaggle."""
    destination.mkdir(parents=True, exist_ok=True)
    config = _resolve_stage_config(config_path)
    template = (TEMPLATE_DIR / "qwen3_v0.py").read_text(encoding="utf-8")
    if template.count(CONFIG_SENTINEL) != 1:
        raise ValueError("Kaggle template must contain exactly one config sentinel")
    rendered = template.replace(
        CONFIG_SENTINEL,
        json.dumps(config, ensure_ascii=False, sort_keys=True),
    )
    compile(rendered, str(destination / "qwen3_v0.py"), "exec")
    (destination / "qwen3_v0.py").write_text(rendered, encoding="utf-8")

    metadata = _load_json(TEMPLATE_DIR / "kernel-metadata.template.json")
    metadata["id"] = f"{owner}/{slug}"
    metadata["title"] = slug.replace("-", " ").title()
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (destination / "resolved_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def _run(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)


def _write_log(path: Path, result: subprocess.CompletedProcess[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "COMMAND\n"
        + " ".join(result.args)
        + "\n\nSTDOUT\n"
        + result.stdout
        + "\nSTDERR\n"
        + result.stderr,
        encoding="utf-8",
    )


def _ensure_success(result: subprocess.CompletedProcess[str], action: str) -> None:
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"Kaggle {action} failed: {detail or 'unknown error'}")


def _status(kaggle_cli: str, kernel_ref: str, output_dir: Path) -> str:
    result = _run([kaggle_cli, "kernels", "status", kernel_ref])
    _write_log(output_dir / "status.log", result)
    _ensure_success(result, "kernel status")
    state = (result.stdout + result.stderr).strip().lower()
    print(state)
    return state


def _validate_download(output_dir: Path) -> Path:
    bundle_candidates = (
        output_dir / "qwen3_v0_90_bundle",
        output_dir,
    )
    bundle = next(
        (candidate for candidate in bundle_candidates if (candidate / "metrics.json").is_file()),
        None,
    )
    if bundle is None:
        raise RuntimeError(f"Downloaded Kaggle output does not contain a V0 bundle: {output_dir}")

    src_dir = PROJECT_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from intent_mlops.training.contracts import TrainingOutputContract

    metrics, manifest = TrainingOutputContract().validate(bundle)
    summary = {
        "bundle": str(bundle),
        "model_version": manifest.get("model_version"),
        "stage": manifest.get("stage"),
        "macro_f1": metrics.macro_f1,
        "old_intent_f1": metrics.old_intent_f1,
        "ood_auroc": metrics.ood_auroc,
        "training_time_sec": metrics.training_time_sec,
    }
    (output_dir / "download_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return bundle


def _download(kaggle_cli: str, kernel_ref: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = _run([kaggle_cli, "kernels", "output", kernel_ref, "-p", str(output_dir), "--force"])
    _write_log(output_dir / "download.log", result)
    _ensure_success(result, "kernel output download")
    return _validate_download(output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the private Qwen3-4B QLoRA Stage-0 job through Kaggle CLI/API."
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=("submit", "status", "download", "prepare"),
        default="submit",
    )
    parser.add_argument("--owner", required=True, help="Kaggle profile username/slug.")
    parser.add_argument("--slug", default="qwen3-4b-qlora-v0-90")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=PROJECT_ROOT / "runtime" / "kaggle" / "prepared-qwen3-v0-90",
    )
    parser.add_argument("--wait", action="store_true", help="Wait and download after submit.")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-wait-seconds", type=int, default=21_600)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    kernel_ref = f"{args.owner}/{args.slug}"
    output_dir = args.output_dir.resolve()

    if args.action == "prepare":
        prepared = prepare_job(
            args.owner, args.slug, args.prepared_dir.resolve(), args.config.resolve()
        )
        print(f"Prepared Kaggle payload without submitting: {prepared}")
        return 0

    kaggle_cli = _find_kaggle_cli()
    if kaggle_cli is None:
        print(
            "Kaggle CLI is not installed. Install it with: .venv/bin/pip install kaggle",
            file=sys.stderr,
        )
        return 2

    if args.action == "status":
        _status(kaggle_cli, kernel_ref, output_dir)
        return 0
    if args.action == "download":
        _download(kaggle_cli, kernel_ref, output_dir)
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen3-v0-kaggle-") as temporary:
        job_dir = prepare_job(args.owner, args.slug, Path(temporary), args.config.resolve())
        result = _run(
            [
                kaggle_cli,
                "kernels",
                "push",
                "-p",
                str(job_dir),
                "--accelerator",
                "NvidiaTeslaT4",
            ]
        )
        _write_log(output_dir / "push.log", result)
        _ensure_success(result, "kernel push")
    print(f"Submitted private Kaggle V0 run: {kernel_ref}")
    if not args.wait:
        print(
            "The local process can stop now. Check later with:\n"
            f"  python -m pipelines.run_kaggle_qwen3_v0 status --owner {args.owner}"
        )
        return 0

    deadline = time.monotonic() + args.max_wait_seconds
    while time.monotonic() < deadline:
        state = _status(kaggle_cli, kernel_ref, output_dir)
        if "complete" in state:
            _download(kaggle_cli, kernel_ref, output_dir)
            return 0
        if any(token in state for token in ("error", "failed", "cancel")):
            raise RuntimeError(f"Kaggle run ended unsuccessfully: {state}")
        time.sleep(args.poll_seconds)
    raise TimeoutError(f"Kaggle run did not finish within {args.max_wait_seconds} seconds")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, TimeoutError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
