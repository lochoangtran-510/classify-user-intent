"""Build and freeze the Stage-1 continual QLoRA training policy."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from intent_mlops.training.contracts import ContinualTrainingOutputContract, ContractError
from intent_mlops.training.policy import (
    build_training_sensitivity_report,
    freeze_training_policy,
    load_frozen_training_policy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRAFT = PROJECT_ROOT / "configs" / "training_policy_stage1.yaml"
DEFAULT_REPORT = PROJECT_ROOT / "runtime" / "training" / "stage1_sensitivity.json"
DEFAULT_FROZEN = PROJECT_ROOT / "runtime" / "training" / "frozen_policy.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    report = commands.add_parser("sensitivity")
    report.add_argument("--observations", type=Path, required=True)
    report.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    report.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--sensitivity", type=Path, default=DEFAULT_REPORT)
    freeze.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    freeze.add_argument("--output", type=Path, default=DEFAULT_FROZEN)
    observe = commands.add_parser("observe")
    observe.add_argument("--snapshot", type=Path, required=True)
    observe.add_argument("--candidate-bundle", type=Path, required=True)
    observe.add_argument("--promotion-decision", type=Path, required=True)
    observe.add_argument("--output", type=Path, required=True)
    observe.add_argument("--append", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.action == "observe":
        snapshot = _load_json(args.snapshot / "promotion_data_manifest.json")
        metrics, manifest = ContinualTrainingOutputContract().validate(args.candidate_bundle)
        decision = _load_json(args.promotion_decision)
        if not isinstance(decision.get("accepted"), bool):
            raise ContractError("promotion decision must contain a boolean accepted field")
        expected_comparison = str(
            snapshot.get(
                "comparison_id",
                f"{snapshot['champion_version']}--{snapshot['candidate_version']}",
            )
        )
        if str(decision.get("comparison_id")) != expected_comparison:
            raise ContractError("promotion decision does not match the training snapshot")
        if str(manifest["model_version"]) != str(snapshot["candidate_version"]):
            raise ContractError("candidate bundle does not match the training snapshot")
        row = {
            "replay_per_old_intent": snapshot["replay_per_old_intent"],
            "min_train_samples_per_new_intent": snapshot[
                "min_train_samples_per_new_intent"
            ],
            "early_stopping_patience": manifest["checkpoint_selection"][
                "early_stopping_patience"
            ],
            "old_validation_macro_f1": metrics["old_intent_f1"],
            "new_validation_macro_f1": metrics["new_intent_f1"],
            "harmonic_old_new_macro_f1": metrics["harmonic_f1"],
            "promotion_passed": decision["accepted"],
            "gpu_minutes": metrics["training_time_sec"] / 60.0,
            "initialized_from_champion_adapter": manifest[
                "initialized_from_champion_adapter"
            ],
            "candidate_version": manifest["model_version"],
            "training_policy_sha256": manifest["training_policy_sha256"],
            "promotion_policy_sha256": decision.get("policy_hash"),
        }
        _write_jsonl_row(args.output, row, append=args.append)
        print(json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    draft = _load_yaml(args.draft)
    if args.action == "sensitivity":
        report = build_training_sensitivity_report(draft, _load_jsonl(args.observations))
        _write_json(args.output, report)
        print(f"Training sensitivity report: {args.output.resolve()}")
        return 0
    envelope = freeze_training_policy(
        draft,
        _load_json(args.sensitivity),
        _load_yaml(args.selection),
        frozen_at=datetime.now(UTC).isoformat(),
    )
    if args.output.exists() and load_frozen_training_policy(args.output) != envelope:
        raise ContractError(
            "refusing to overwrite an existing frozen training policy; use a new policy_id"
        )
    if not args.output.exists():
        _write_json(args.output, envelope)
    print(f"Training policy frozen: {args.output.resolve()}")
    print(f"policy_sha256={envelope['policy_sha256']}")
    return 0


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON object expected: {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML mapping expected: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl_row(path: Path, value: dict[str, Any], *, append: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ContractError, TypeError, ValueError) as exc:
        print(str(exc))
        raise SystemExit(2) from exc
