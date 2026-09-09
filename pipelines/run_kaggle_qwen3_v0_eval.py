"""Prepare, submit, monitor, and download the V0 OOD calibration job."""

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
TEMPLATE_DIR = PROJECT_ROOT / "kaggle" / "qwen3_4b_v0_eval"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "qwen3_v0_ood_calibration.yaml"
DEFAULT_PROTOTYPE_CONFIG = PROJECT_ROOT / "configs" / "qwen3_v0_ood_prototype.yaml"
DEFAULT_PARENT_BUNDLE = PROJECT_ROOT / "runtime" / "kaggle" / "qwen3-v0-90" / "qwen3_v0_90_bundle"
DEFAULT_OUTPUT = PROJECT_ROOT / "runtime" / "kaggle" / "qwen3-v0-ood-calibration"
DEFAULT_PREPARED = PROJECT_ROOT / "runtime" / "kaggle" / "prepared-qwen3-v0-ood-calibration"
DEFAULT_PROTOTYPE_OUTPUT = PROJECT_ROOT / "runtime" / "kaggle" / "qwen3-v0-prototype-ood"
DEFAULT_PROTOTYPE_PREPARED = PROJECT_ROOT / "runtime" / "kaggle" / "prepared-qwen3-v0-prototype-ood"
CONFIG_SENTINEL = "__INTENT_MLOPS_V0_EVAL_CONFIG_JSON__"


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


def _resolve_config(
    config_path: Path, parent_bundle: Path, parent_kernel_ref: str
) -> dict[str, Any]:
    from intent_mlops.training.contracts import TrainingOutputContract

    _metrics, manifest = TrainingOutputContract().validate(parent_bundle)
    if manifest.get("model_version") != "qwen3-v0-90":
        raise ValueError("The calibration parent must be the qwen3-v0-90 adapter")
    if manifest.get("stage") != "stage0" or manifest.get("serving_mode") != "generative_label":
        raise ValueError("The calibration parent must be the Stage-0 generative-label adapter")

    label_schema_path = parent_bundle / "label_schema.json"
    label_schema = _load_json(label_schema_path)
    intents = label_schema.get("intents")
    if not isinstance(intents, list):
        raise TypeError("Parent label_schema.json must contain an intents list")
    known_intents = [str(item["name"]) for item in intents]
    if len(known_intents) != 90 or len(set(known_intents)) != 90:
        raise ValueError("Parent adapter must contain exactly 90 unique intents")

    staged_registry_path = (
        PROJECT_ROOT / "data" / "processed" / "clinc_cgid_90_20_20_20_v1" / "label_registry.json"
    )
    staged_manifest_path = staged_registry_path.with_name("manifest.json")
    staged_registry = _load_json(staged_registry_path)
    staged_manifest = _load_json(staged_manifest_path)
    expected_known = staged_registry["known_intents_after_stage"]["stage0"]
    if known_intents != expected_known:
        raise ValueError("Parent adapter label order differs from the versioned Stage-0 registry")
    if label_schema.get("schema_version") != staged_registry.get("schema_version"):
        raise ValueError("Parent adapter schema version differs from staged CLINC data")

    adapter_dir = parent_bundle / "adapter"
    parent_files = {
        "manifest_sha256": parent_bundle / "training_manifest.json",
        "adapter_config_sha256": adapter_dir / "adapter_config.json",
        "adapter_model_sha256": adapter_dir / "adapter_model.safetensors",
        "label_schema_sha256": label_schema_path,
    }
    config = _load_config(config_path)
    resolved = json.loads(json.dumps(config))
    resolved["parent_artifact"] = {
        "kernel_ref": parent_kernel_ref,
        "model_version": manifest["model_version"],
        "base_model": manifest["base_model"],
        "base_model_revision": manifest["base_model_resolved_revision"],
        **{name: _sha256(path) for name, path in parent_files.items()},
    }
    resolved["data"].update(
        {
            "schema_version": staged_registry["schema_version"],
            "known_intents": known_intents,
            "intent_to_domain": staged_registry["intent_to_domain"],
            "intent_to_origin_stage": staged_registry["intent_to_origin_stage"],
            "source_sha256": staged_manifest["source_sha256"],
            "stage0_seed": staged_manifest["seed"],
            "stage0_train_sha256": staged_manifest["artifact_sha256"]["initial_train_stage0"],
        }
    )
    return resolved


def prepare_job(
    owner: str,
    slug: str,
    parent_kernel_ref: str,
    destination: Path,
    config_path: Path = DEFAULT_CONFIG,
    parent_bundle: Path = DEFAULT_PARENT_BUNDLE,
) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    config = _resolve_config(config_path, parent_bundle, parent_kernel_ref)
    template = (TEMPLATE_DIR / "qwen3_v0_eval.py").read_text(encoding="utf-8")
    if template.count(CONFIG_SENTINEL) != 1:
        raise ValueError("Evaluation template must contain exactly one config sentinel")
    rendered = template.replace(
        CONFIG_SENTINEL, json.dumps(config, ensure_ascii=False, sort_keys=True)
    )
    compile(rendered, str(destination / "qwen3_v0_eval.py"), "exec")
    (destination / "qwen3_v0_eval.py").write_text(rendered, encoding="utf-8")

    metadata = _load_json(TEMPLATE_DIR / "kernel-metadata.template.json")
    metadata["id"] = f"{owner}/{slug}"
    metadata["title"] = slug.replace("-", " ").title()
    metadata["kernel_sources"] = [parent_kernel_ref]
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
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
    _ensure_success(result, "evaluation kernel status")
    state = (result.stdout + result.stderr).strip().lower()
    print(state, flush=True)
    return state


def _validate_download(output_dir: Path, expected_config: dict[str, Any]) -> Path:
    candidates = (output_dir / "qwen3_v0_ood_calibration_bundle", output_dir)
    bundle = next(
        (candidate for candidate in candidates if (candidate / "threshold.json").is_file()),
        None,
    )
    if bundle is None:
        raise RuntimeError(f"Downloaded output does not contain a calibration bundle: {output_dir}")
    required = (
        "threshold.json",
        "validation_metrics.json",
        "validation_predictions.parquet",
        "test_metrics.json",
        "test_predictions.parquet",
        "quality_gate.json",
        "evaluation_manifest.json",
        "resolved_evaluation_config.json",
    )
    missing = [name for name in required if not (bundle / name).is_file()]
    if missing:
        raise RuntimeError(f"Calibration bundle is missing: {', '.join(missing)}")
    threshold = _load_json(bundle / "threshold.json")
    validation = _load_json(bundle / "validation_metrics.json")
    test = _load_json(bundle / "test_metrics.json")
    gate = _load_json(bundle / "quality_gate.json")
    manifest = _load_json(bundle / "evaluation_manifest.json")
    if manifest.get("training_performed") is not False or manifest.get("gradient_updates") != 0:
        raise RuntimeError("Evaluation bundle does not prove the no-training invariant")
    if manifest.get("threshold_locked_before_test") is not True:
        raise RuntimeError("Evaluation bundle does not prove threshold-before-test ordering")
    if manifest.get("future_intents_used_for_calibration") is not False:
        raise RuntimeError("Future intents were used during calibration")
    if threshold.get("test_accessed_before_lock") is not False:
        raise RuntimeError("Test data was accessed before threshold lock")
    if threshold.get("selection_future_intent_samples") != 0:
        raise RuntimeError("Future-intent samples leaked into threshold selection")
    expected_candidates = expected_config.get("detector", {}).get(
        "candidates", ["explicit_oos_probability"]
    )
    selected_detector = threshold.get("detector_name", "explicit_oos_probability")
    if selected_detector not in expected_candidates:
        raise RuntimeError("Selected detector is not one of the declared validation candidates")
    selected = float(threshold["threshold"])
    if selected != float(validation["threshold"]) or selected != float(test["threshold"]):
        raise RuntimeError("Threshold differs between calibration and frozen test evaluation")
    if manifest.get("parent_artifact") != expected_config["parent_artifact"]:
        raise RuntimeError("Downloaded evaluation lineage differs from the submitted parent")

    # Reading both parquet files also catches truncated or malformed downloads.
    import pandas as pd

    validation_rows = pd.read_parquet(bundle / "validation_predictions.parquet")
    test_rows = pd.read_parquet(bundle / "test_predictions.parquet")
    if len(validation_rows) != 1_900 or len(test_rows) != 5_500:
        raise RuntimeError(
            f"Unexpected prediction counts: validation={len(validation_rows)}, test={len(test_rows)}"
        )
    if "future_intent" in set(validation_rows["category"]):
        raise RuntimeError("Validation prediction file contains future intents")
    if "prototype_cosine_distance" in expected_candidates:
        prototype_path = bundle / "prototype_detector.safetensors"
        labels_path = bundle / "prototype_labels.json"
        if not prototype_path.is_file() or not labels_path.is_file():
            raise RuntimeError("Prototype evaluation bundle is missing detector artifacts")
        labels = _load_json(labels_path)
        if labels.get("labels") != expected_config["data"]["known_intents"]:
            raise RuntimeError("Prototype label order differs from the Stage-0 schema")

    summary = {
        "bundle": str(bundle),
        "model_version": manifest["model_version"],
        "detector_name": selected_detector,
        "threshold": selected,
        "validation_ood_f1": validation["ood_f1"],
        "test_known_macro_f1": test["known_macro_f1"],
        "test_ood_f1": test["ood_f1"],
        "test_true_oos_recall": test["true_oos_recall"],
        "test_future_unknown_recall": test["future_unknown_recall"],
        "quality_gate_accepted": gate["accepted"],
        "failed_checks": gate["failed_checks"],
    }
    (output_dir / "download_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return bundle


def _download(
    kaggle_cli: str,
    kernel_ref: str,
    output_dir: Path,
    expected_config: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = _run([kaggle_cli, "kernels", "output", kernel_ref, "-p", str(output_dir), "--force"])
    _write_log(output_dir / "download.log", result)
    _ensure_success(result, "evaluation output download")
    return _validate_download(output_dir, expected_config)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate the downloaded Qwen3 V0 adapter on Kaggle without training."
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=("submit", "status", "download", "prepare"),
        default="submit",
    )
    parser.add_argument("--owner", required=True, help="Kaggle profile username/slug.")
    parser.add_argument(
        "--profile",
        choices=("baseline", "prototype"),
        default="baseline",
        help="Evaluation profile. Prototype still calibrates without future intents.",
    )
    parser.add_argument("--slug", default=None)
    parser.add_argument("--parent-kernel", default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--parent-bundle", type=Path, default=DEFAULT_PARENT_BUNDLE)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--prepared-dir", type=Path, default=None)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-wait-seconds", type=int, default=7_200)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.profile == "prototype":
        args.slug = args.slug or "qwen3-4b-v0-prototype-ood"
        args.config = args.config or DEFAULT_PROTOTYPE_CONFIG
        args.output_dir = args.output_dir or DEFAULT_PROTOTYPE_OUTPUT
        args.prepared_dir = args.prepared_dir or DEFAULT_PROTOTYPE_PREPARED
    else:
        args.slug = args.slug or "qwen3-4b-v0-ood-calibration"
        args.config = args.config or DEFAULT_CONFIG
        args.output_dir = args.output_dir or DEFAULT_OUTPUT
        args.prepared_dir = args.prepared_dir or DEFAULT_PREPARED
    parent_kernel_ref = args.parent_kernel or f"{args.owner}/qwen3-4b-qlora-v0-90"
    config_path = args.config.resolve()
    parent_bundle = args.parent_bundle.resolve()
    resolved_config = _resolve_config(config_path, parent_bundle, parent_kernel_ref)
    kernel_ref = f"{args.owner}/{args.slug}"
    output_dir = args.output_dir.resolve()

    if args.action == "prepare":
        prepared = prepare_job(
            args.owner,
            args.slug,
            parent_kernel_ref,
            args.prepared_dir.resolve(),
            config_path,
            parent_bundle,
        )
        print(f"Prepared evaluation-only Kaggle payload: {prepared}")
        return 0

    kaggle_cli = _find_kaggle_cli()
    if kaggle_cli is None:
        print("Kaggle CLI is not installed in the active environment.", file=sys.stderr)
        return 2
    if args.action == "status":
        _status(kaggle_cli, kernel_ref, output_dir)
        return 0
    if args.action == "download":
        _download(kaggle_cli, kernel_ref, output_dir, resolved_config)
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen3-v0-eval-kaggle-") as temporary:
        job_dir = prepare_job(
            args.owner,
            args.slug,
            parent_kernel_ref,
            Path(temporary),
            config_path,
            parent_bundle,
        )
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
        _ensure_success(result, "evaluation kernel push")
    print(f"Submitted private evaluation-only run: {kernel_ref}", flush=True)
    if not args.wait:
        print(
            "The remote evaluation can continue after this process stops. Check with:\n"
            "  .venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval status "
            f"--owner {args.owner} --profile {args.profile}"
        )
        return 0

    deadline = time.monotonic() + args.max_wait_seconds
    while time.monotonic() < deadline:
        state = _status(kaggle_cli, kernel_ref, output_dir)
        if "complete" in state:
            _download(kaggle_cli, kernel_ref, output_dir, resolved_config)
            return 0
        if any(token in state for token in ("error", "failed", "cancel")):
            raise RuntimeError(f"Kaggle evaluation ended unsuccessfully: {state}")
        time.sleep(args.poll_seconds)
    raise TimeoutError(f"Kaggle evaluation did not finish within {args.max_wait_seconds} seconds")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, TimeoutError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
