"""Develop, freeze, and apply the continual retraining policy."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from intent_mlops.evaluation.calibration import (
    CalibrationEvidence,
    FrozenCalibrationGate,
    OODThresholdStore,
)
from intent_mlops.retraining.decision_store import RetrainDecisionStore
from intent_mlops.retraining.evidence import RetrainEvidence, RetrainProtocolError
from intent_mlops.retraining.monitoring import (
    MonitoringBaselineStore,
    WindowObservation,
    fit_stable_baseline,
)
from intent_mlops.retraining.policy import (
    FrozenRetrainPolicy,
    build_retrain_sensitivity_report,
    freeze_retrain_policy,
    load_frozen_retrain_policy,
)
from intent_mlops.retraining.review_selection import (
    ReviewCandidate,
    StratifiedReviewSelector,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRAFT = PROJECT_ROOT / "configs" / "retrain_policy_stage1.yaml"
DEFAULT_SENSITIVITY = PROJECT_ROOT / "runtime" / "retraining" / "stage1_sensitivity.json"
DEFAULT_FROZEN = PROJECT_ROOT / "runtime" / "retraining" / "frozen_policy.json"
DEFAULT_DECISIONS = PROJECT_ROOT / "runtime" / "retraining" / "decisions"
DEFAULT_BASELINES = PROJECT_ROOT / "runtime" / "retraining" / "monitoring_baselines.json"
DEFAULT_THRESHOLDS = PROJECT_ROOT / "runtime" / "retraining" / "ood_thresholds.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Develop on Stage 1, freeze, then apply the retrain policy."
    )
    commands = parser.add_subparsers(dest="action", required=True)

    sensitivity = commands.add_parser("sensitivity")
    sensitivity.add_argument(
        "--observations",
        type=Path,
        action="append",
        required=True,
        help=(
            "Repeatable input: simulator report JSON, one observation JSON, or JSONL. "
            "Add GPU promotion observations after CPU simulation."
        ),
    )
    sensitivity.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    sensitivity.add_argument("--output", type=Path, default=DEFAULT_SENSITIVITY)

    freeze = commands.add_parser("freeze")
    freeze.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    freeze.add_argument("--sensitivity", type=Path, default=DEFAULT_SENSITIVITY)
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--output", type=Path, default=DEFAULT_FROZEN)

    baseline = commands.add_parser("fit-baseline")
    baseline.add_argument("--windows", type=Path, required=True)
    baseline.add_argument("--policy", type=Path, default=DEFAULT_FROZEN)
    baseline.add_argument("--baseline-version", required=True)
    baseline.add_argument("--store", type=Path, default=DEFAULT_BASELINES)

    select_reviews = commands.add_parser("select-reviews")
    select_reviews.add_argument("--candidates", type=Path, required=True)
    select_reviews.add_argument("--policy", type=Path, default=DEFAULT_FROZEN)
    select_reviews.add_argument("--output", type=Path, required=True)
    select_reviews.add_argument("--seed", type=int, default=42)

    decide = commands.add_parser("decide")
    decide.add_argument("--evidence", type=Path, required=True)
    decide.add_argument("--policy", type=Path, default=DEFAULT_FROZEN)
    decide.add_argument("--decision-dir", type=Path, default=DEFAULT_DECISIONS)

    calibration = commands.add_parser("evaluate-calibration")
    calibration.add_argument("--evidence-dir", type=Path, required=True)
    calibration.add_argument("--policy", type=Path, default=DEFAULT_FROZEN)
    calibration.add_argument("--output", type=Path, required=True)

    promote = commands.add_parser("promote-calibration")
    promote.add_argument("--evidence-dir", type=Path, required=True)
    promote.add_argument("--policy", type=Path, default=DEFAULT_FROZEN)
    promote.add_argument("--store", type=Path, default=DEFAULT_THRESHOLDS)

    rollback = commands.add_parser("rollback-calibration")
    rollback.add_argument("--store", type=Path, default=DEFAULT_THRESHOLDS)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.action == "sensitivity":
        draft = _load_yaml(args.draft)
        observations = [
            row for path in args.observations for row in _load_observations(path)
        ]
        report = build_retrain_sensitivity_report(draft, observations)
        _write_json(args.output, report)
        print(f"Stage-1 retrain sensitivity written: {args.output.resolve()}")
        return 0

    if args.action == "freeze":
        envelope = freeze_retrain_policy(
            _load_yaml(args.draft),
            _load_json(args.sensitivity),
            _load_yaml(args.selection),
            frozen_at=datetime.now(UTC).isoformat(),
        )
        output = args.output.resolve()
        if output.exists() and load_frozen_retrain_policy(output) != envelope:
            raise RetrainProtocolError("refusing to overwrite an existing frozen retrain policy")
        if not output.exists():
            _write_json(output, envelope)
        print(f"Retrain policy frozen: {output}")
        print(f"policy_sha256={envelope['policy_sha256']}")
        return 0

    if args.action == "fit-baseline":
        envelope = load_frozen_retrain_policy(args.policy)
        policy = envelope["policy"]
        observations = [WindowObservation.from_dict(row) for row in _load_jsonl(args.windows)]
        selected = policy["selected"]
        if any(item.request_count != int(selected["window_size"]) for item in observations):
            raise RetrainProtocolError("baseline observations do not use the frozen window size")
        baseline = fit_stable_baseline(
            observations,
            baseline_version=args.baseline_version,
            alert_quantile=float(policy["monitoring"]["alert_quantile"]),
            minimum_stable_windows=int(policy["monitoring"]["minimum_stable_windows"]),
        )
        MonitoringBaselineStore(args.store).save_and_activate(baseline)
        print(json.dumps(baseline.to_envelope(), indent=2, sort_keys=True))
        return 0

    if args.action == "decide":
        evidence = RetrainEvidence.from_dict(_load_json(args.evidence))
        decision = FrozenRetrainPolicy(args.policy).decide(evidence)
        path = RetrainDecisionStore(args.decision_dir).save(decision)
        print(json.dumps(decision.to_dict(), indent=2, sort_keys=True))
        print(f"decision_artifact={path.resolve()}")
        return 0

    if args.action == "select-reviews":
        envelope = load_frozen_retrain_policy(args.policy)
        policy = envelope["policy"]
        candidates = [
            ReviewCandidate(
                sample_id=str(row["sample_id"]),
                model_version=str(row["model_version"]),
                predicted_label=str(row["predicted_label"]),
                ood_score=float(row["ood_score"]),
                confidence=float(row["confidence"]),
            )
            for row in _load_jsonl(args.candidates)
        ]
        selection = StratifiedReviewSelector(
            budget=int(policy["selected"]["review_budget_per_window"]),
            audit_fraction=float(policy["review"]["audit_fraction"]),
            seed=args.seed,
        ).select(candidates)
        _write_json(args.output, selection.to_dict())
        print(json.dumps(selection.to_dict(), indent=2, sort_keys=True))
        return 0

    if args.action in {"evaluate-calibration", "promote-calibration"}:
        evidence = CalibrationEvidence.load(args.evidence_dir)
        decision = FrozenCalibrationGate(args.policy).evaluate(args.evidence_dir)
        if args.action == "evaluate-calibration":
            _write_json(args.output, decision.to_dict())
            print(json.dumps(decision.to_dict(), indent=2, sort_keys=True))
            return 0 if decision.accepted else 3
        current = OODThresholdStore(args.store).promote(decision, evidence)
        print(json.dumps(current, indent=2, sort_keys=True))
        return 0

    restored = OODThresholdStore(args.store).rollback()
    print(json.dumps(restored, indent=2, sort_keys=True))
    return 0


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RetrainProtocolError(f"invalid YAML: {path}") from exc
    if not isinstance(value, dict):
        raise RetrainProtocolError(f"YAML mapping expected: {path}")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrainProtocolError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise RetrainProtocolError(f"JSON object expected: {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrainProtocolError(f"invalid JSONL: {path}") from exc
    if not all(isinstance(row, dict) for row in rows):
        raise RetrainProtocolError(f"JSON objects expected: {path}")
    return rows


def _load_observations(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RetrainProtocolError(f"cannot read observations: {path}") from exc
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return _load_jsonl(path)
    if isinstance(value, dict) and isinstance(value.get("observations"), list):
        rows = value["observations"]
    elif isinstance(value, dict):
        rows = [value]
    elif isinstance(value, list):
        rows = value
    else:
        raise RetrainProtocolError(f"invalid observation artifact: {path}")
    if not all(isinstance(row, dict) for row in rows):
        raise RetrainProtocolError(f"observation objects expected: {path}")
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RetrainProtocolError as exc:
        print(str(exc))
        raise SystemExit(2) from exc
