"""Develop, freeze, and apply the continual-learning promotion policy."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from intent_mlops.evaluation.promotion import (
    DevelopmentDataGate,
    FrozenPromotionGate,
    PromotionEvidence,
    PromotionProtocolError,
    build_sensitivity_report,
    evaluate_frozen_policy,
    freeze_policy,
    load_frozen_policy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRAFT = PROJECT_ROOT / "configs" / "promotion_policy_stage1.yaml"
DEFAULT_SENSITIVITY = PROJECT_ROOT / "runtime" / "promotion" / "stage1_sensitivity.json"
DEFAULT_FROZEN_POLICY = PROJECT_ROOT / "runtime" / "promotion" / "frozen_policy.json"


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise PromotionProtocolError(f"invalid YAML file: {path}") from exc
    if not isinstance(value, dict):
        raise PromotionProtocolError(f"YAML mapping expected: {path}")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionProtocolError(f"invalid JSON file: {path}") from exc
    if not isinstance(value, dict):
        raise PromotionProtocolError(f"JSON object expected: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop the promotion policy on Stage 1, freeze it, then apply it "
            "unchanged to Stage 2/3."
        )
    )
    subparsers = parser.add_subparsers(dest="action", required=True)

    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--input-dir", type=Path, required=True)
    preflight.add_argument("--policy", type=Path, default=DEFAULT_FROZEN_POLICY)

    development_preflight = subparsers.add_parser("preflight-development")
    development_preflight.add_argument("--input-dir", type=Path, required=True)
    development_preflight.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)

    validate = subparsers.add_parser("validate-evidence")
    validate.add_argument("--evidence-dir", type=Path, required=True)

    sensitivity = subparsers.add_parser("sensitivity")
    sensitivity.add_argument("--evidence-dir", type=Path, required=True)
    sensitivity.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    sensitivity.add_argument("--output", type=Path, default=DEFAULT_SENSITIVITY)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    freeze.add_argument("--sensitivity", type=Path, default=DEFAULT_SENSITIVITY)
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--output", type=Path, default=DEFAULT_FROZEN_POLICY)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--evidence-dir", type=Path, required=True)
    evaluate.add_argument("--policy", type=Path, default=DEFAULT_FROZEN_POLICY)
    evaluate.add_argument("--output", type=Path, required=True)

    evaluate_development = subparsers.add_parser("evaluate-development")
    evaluate_development.add_argument("--evidence-dir", type=Path, required=True)
    evaluate_development.add_argument("--policy", type=Path, default=DEFAULT_FROZEN_POLICY)
    evaluate_development.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.action == "preflight-development":
        draft = _load_yaml(args.draft.resolve())
        gate = DevelopmentDataGate(draft)
        result = gate.validate_training_input(args.input_dir.resolve())
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.action == "preflight":
        gate = FrozenPromotionGate(args.policy.resolve())
        result = gate.validate_training_input(args.input_dir.resolve())
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.action == "validate-evidence":
        evidence = PromotionEvidence.load(args.evidence_dir.resolve())
        print(
            json.dumps(
                {
                    "valid": True,
                    "comparison_id": evidence.comparison_id,
                    "old_samples": len(evidence.old_rows),
                    "new_samples": len(evidence.new_rows),
                    "ood_samples": len(evidence.ood_rows),
                    "future_calibration_samples": 0,
                },
                indent=2,
            )
        )
        return 0

    if args.action == "sensitivity":
        evidence = PromotionEvidence.load(args.evidence_dir.resolve())
        draft = _load_yaml(args.draft.resolve())
        report = build_sensitivity_report(draft, evidence)
        output = args.output.resolve()
        _write_json(output, report)
        print(f"Stage-1 sensitivity report written: {output}")
        print(json.dumps(report["observed"], indent=2, sort_keys=True))
        return 0

    if args.action == "freeze":
        draft = _load_yaml(args.draft.resolve())
        report = _load_json(args.sensitivity.resolve())
        selection = _load_yaml(args.selection.resolve())
        envelope = freeze_policy(
            draft,
            report,
            selection,
            frozen_at=datetime.now(UTC).isoformat(),
        )
        output = args.output.resolve()
        if output.exists():
            existing = load_frozen_policy(output)
            if existing != envelope:
                raise PromotionProtocolError(
                    "refusing to overwrite an existing frozen policy; create a new policy_id"
                )
        else:
            _write_json(output, envelope)
        print(f"Promotion policy frozen: {output}")
        print(f"policy_sha256={envelope['policy_sha256']}")
        return 0

    envelope = load_frozen_policy(args.policy.resolve())
    evidence = PromotionEvidence.load(args.evidence_dir.resolve())
    decision = evaluate_frozen_policy(
        envelope,
        evidence,
        allow_development_evidence=args.action == "evaluate-development",
    )
    output = args.output.resolve()
    _write_json(output, decision.to_dict())
    print(json.dumps(decision.to_dict(), indent=2, sort_keys=True))
    return 0 if decision.accepted else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PromotionProtocolError as exc:
        print(str(exc))
        raise SystemExit(2) from exc
