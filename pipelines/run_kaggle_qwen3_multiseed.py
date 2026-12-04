"""Prepare, submit, monitor, and download autonomous multi-seed Qwen3-4B continual Kaggle jobs."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = PROJECT_ROOT / "kaggle" / "qwen3_4b_multiseed_continual"
LOCK_PATH = PROJECT_ROOT / "configs" / "full_stream_continuation_lock.json"
CONFIG_SENTINEL = "__INTENT_MLOPS_MULTISEED_CONFIG_JSON__"
BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
BASE_MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def _find_kaggle_cli() -> str | None:
    adjacent = Path(sys.executable).with_name("kaggle")
    if adjacent.is_file():
        return str(adjacent)
    return shutil.which("kaggle")


def _dataset_dir(seed: int) -> Path:
    if seed == 42:
        return PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
    return PROJECT_ROOT / f"data/processed/clinc_cgid_90_20_20_20_seed{seed}"


def _default_v0_slug(seed: int) -> str:
    if seed == 42:
        return "qwen3-4b-qlora-v0-90"
    return f"qwen3-4b-qlora-v0-90-seed{seed}"


def _default_v0_model_version(seed: int) -> str:
    if seed == 42:
        return "qwen3-v0-90"
    return f"qwen3-v0-90-seed{seed}"


def prepare_job(
    *,
    owner: str,
    seed: int,
    slug: str,
    v0_kernel: str,
    calibration_policy: str,
    destination: Path,
    v0_bundle: Path | None = None,
    resume_progress: Path | None = None,
) -> Path:
    data_dir = _dataset_dir(seed)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    lock_envelope = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    protocol = lock_envelope["protocol"]

    data_files = (
        "initial_train_stage0.jsonl",
        "stream.jsonl",
        "oracle.jsonl",
        "validation_pool.jsonl",
        "test_pool.jsonl",
        "label_registry.json",
    )
    embedded_data = {
        name: (data_dir / name).read_text(encoding="utf-8") for name in data_files
    }
    data_sha256 = {
        name: hashlib.sha256(content.encode("utf-8")).hexdigest()
        for name, content in embedded_data.items()
    }

    adapter_sha = None
    if v0_bundle is not None and (v0_bundle / "adapter" / "adapter_model.safetensors").is_file():
        digest = hashlib.sha256()
        with (v0_bundle / "adapter" / "adapter_model.safetensors").open("rb") as h:
            for chunk in iter(lambda: h.read(1024 * 1024), b""):
                digest.update(chunk)
        adapter_sha = digest.hexdigest()

    resume_cycles: list[dict[str, Any]] = []
    if resume_progress is not None:
        prog = json.loads(resume_progress.read_text(encoding="utf-8"))
        if int(prog["seed"]) != seed or str(prog["calibration_policy"]) != calibration_policy:
            raise ValueError(
                f"Resume progress mismatch: expected seed={seed}, policy={calibration_policy}"
            )
        for cyc in prog.get("cycles", []):
            if cyc.get("accepted"):
                raise ValueError(
                    f"Cannot use rejected-cycle resume when cycle {cyc['cycle']} was promoted"
                )
            resume_cycles.append(cyc)

    config: dict[str, Any] = {
        "seed": seed,
        "calibration_policy": calibration_policy,
        "resume_rejected_cycles": resume_cycles,
        "parent_artifact": {
            "kernel_ref": v0_kernel,
            "model_version": _default_v0_model_version(seed),
            "base_model": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "stage0_train_sha256": manifest["artifact_sha256"]["initial_train_stage0"],
            "adapter_model_sha256": adapter_sha,
        },
        "data_sha256": data_sha256,
        "data_zlib_base64": base64.b64encode(
            zlib.compress(json.dumps(embedded_data, ensure_ascii=False).encode("utf-8"), level=9)
        ).decode("ascii"),
        "protocol": {
            "retrain": protocol["retrain"],
            "promotion": protocol["promotion"],
            "training": protocol["training"],
            "monitoring_baseline": protocol["monitoring_baseline"],
            "candidate_calibration": protocol["candidate_calibration"],
        },
    }

    template = (TEMPLATE_DIR / "qwen3_multiseed_continual.py").read_text(encoding="utf-8")
    if template.count(CONFIG_SENTINEL) != 1:
        raise ValueError("Template must contain exactly one CONFIG_SENTINEL")
    rendered = template.replace(
        CONFIG_SENTINEL, json.dumps(config, ensure_ascii=False, sort_keys=True)
    )
    compile(rendered, str(destination / "qwen3_multiseed_continual.py"), "exec")

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "qwen3_multiseed_continual.py").write_text(rendered, encoding="utf-8")

    metadata = json.loads((TEMPLATE_DIR / "kernel-metadata.template.json").read_text(encoding="utf-8"))
    metadata["id"] = f"{owner}/{slug}"
    metadata["title"] = slug.replace("-", " ").title()
    metadata["kernel_sources"] = [v0_kernel]
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "submit", "status", "logs", "download"])
    parser.add_argument("--owner", default="trnhongxunlc")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--slug", default=None)
    parser.add_argument("--v0-kernel", default=None)
    parser.add_argument(
        "--calibration-policy",
        choices=["budget_all", "v0_ood_f1_then_budget"],
        default="budget_all",
    )
    parser.add_argument("--v0-bundle", type=Path, default=None)
    parser.add_argument("--resume-from-progress", type=Path, default=None)
    parser.add_argument("--prepared-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    slug = args.slug or f"qwen3-4b-continual-6000-seed{args.seed}"
    v0_kernel = args.v0_kernel or f"{args.owner}/{_default_v0_slug(args.seed)}"
    prepared_dir = args.prepared_dir or (
        PROJECT_ROOT / f"runtime/kaggle/prepared-qwen3-continual-6000-seed{args.seed}"
    )
    output_dir = args.output_dir or (
        PROJECT_ROOT / f"runtime/kaggle/qwen3-continual-6000-seed{args.seed}"
    )

    if args.action in {"prepare", "submit"}:
        dest = prepare_job(
            owner=args.owner,
            seed=args.seed,
            slug=slug,
            v0_kernel=v0_kernel,
            calibration_policy=args.calibration_policy,
            destination=prepared_dir,
            v0_bundle=args.v0_bundle,
            resume_progress=args.resume_from_progress,
        )
        size_kb = (dest / "qwen3_multiseed_continual.py").stat().st_size / 1024
        print(f"Prepared Kaggle continual payload ({size_kb:.1f} KB): {dest}")
        if args.action == "prepare":
            return

    cli = _find_kaggle_cli()
    if cli is None:
        raise RuntimeError("Kaggle CLI not found")
    ref = f"{args.owner}/{slug}"
    if args.action == "submit":
        subprocess.run(
            [cli, "kernels", "push", "-p", str(prepared_dir), "--accelerator", "NvidiaTeslaT4"],
            check=True,
        )
    elif args.action == "status":
        subprocess.run([cli, "kernels", "status", ref], check=True)
    elif args.action == "logs":
        subprocess.run([cli, "kernels", "output", ref, "-p", str(output_dir)], check=True)
    elif args.action == "download":
        output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [cli, "kernels", "output", ref, "-p", str(output_dir), "--force"], check=True
        )


if __name__ == "__main__":
    main()
