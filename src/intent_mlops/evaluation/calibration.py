from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from intent_mlops.retraining.evidence import RetrainProtocolError, canonical_sha256
from intent_mlops.retraining.policy import load_frozen_retrain_policy


@dataclass(frozen=True)
class CalibrationEvidence:
    root: Path
    manifest: dict[str, Any]
    calibration_rows: tuple[dict[str, Any], ...]
    evaluation_rows: tuple[dict[str, Any], ...]

    @property
    def evidence_sha256(self) -> str:
        return canonical_sha256(
            {
                "manifest": self.manifest,
                "calibration_rows": self.calibration_rows,
                "evaluation_rows": self.evaluation_rows,
            }
        )

    @classmethod
    def load(cls, root: str | Path) -> CalibrationEvidence:
        directory = Path(root)
        manifest = _load_json(directory / "manifest.json")
        calibration_rows = tuple(_load_jsonl(directory / "calibration_predictions.jsonl"))
        evaluation_rows = tuple(_load_jsonl(directory / "evaluation_predictions.jsonl"))
        evidence = cls(directory, manifest, calibration_rows, evaluation_rows)
        evidence.validate()
        return evidence

    def validate(self) -> None:
        required = {
            "evidence_version",
            "champion_version",
            "current_threshold_version",
            "candidate_threshold_version",
            "current_threshold",
            "candidate_threshold",
            "candidate_selected_on_calibration_only",
            "selection_metric",
            "future_intent_samples",
        }
        missing = sorted(required - set(self.manifest))
        if missing:
            raise RetrainProtocolError("calibration manifest is missing: " + ", ".join(missing))
        if self.manifest["candidate_selected_on_calibration_only"] is not True:
            raise RetrainProtocolError(
                "candidate threshold must be selected on the calibration split only"
            )
        if int(self.manifest["future_intent_samples"]) != 0:
            raise RetrainProtocolError("future intents leaked into threshold calibration")
        if self.manifest["selection_metric"] != "ood_f1":
            raise RetrainProtocolError("unsupported calibration selection metric")
        for field in ("current_threshold", "candidate_threshold"):
            value = float(self.manifest[field])
            if not math.isfinite(value):
                raise RetrainProtocolError(f"{field} must be finite")
        required_row = {"sample_id", "is_ood", "score"}
        all_ids: list[str] = []
        for name, rows in (
            ("calibration", self.calibration_rows),
            ("evaluation", self.evaluation_rows),
        ):
            if not rows:
                raise RetrainProtocolError(f"{name} split must not be empty")
            labels: set[bool] = set()
            split_ids: list[str] = []
            for index, row in enumerate(rows):
                missing_row = sorted(required_row - set(row))
                if missing_row:
                    raise RetrainProtocolError(
                        f"{name} row {index} is missing: {', '.join(missing_row)}"
                    )
                if not isinstance(row["is_ood"], bool):
                    raise RetrainProtocolError("is_ood must be boolean")
                score = float(row["score"])
                if not math.isfinite(score):
                    raise RetrainProtocolError("calibration score must be finite")
                labels.add(row["is_ood"])
                split_ids.append(str(row["sample_id"]))
            if labels != {False, True}:
                raise RetrainProtocolError(f"{name} split needs both known and true-OOS samples")
            if len(split_ids) != len(set(split_ids)):
                raise RetrainProtocolError(f"{name} split has duplicate sample IDs")
            all_ids.extend(split_ids)
        if len(all_ids) != len(set(all_ids)):
            raise RetrainProtocolError("calibration and held-out evaluation splits overlap")


@dataclass(frozen=True)
class CalibrationDecision:
    accepted: bool
    policy_id: str
    policy_sha256: str
    champion_version: str
    current_threshold_version: str
    candidate_threshold_version: str
    evidence_sha256: str
    checks: dict[str, bool]
    metrics: dict[str, float]

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(name for name, passed in self.checks.items() if not passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "policy_id": self.policy_id,
            "policy_sha256": self.policy_sha256,
            "champion_version": self.champion_version,
            "current_threshold_version": self.current_threshold_version,
            "candidate_threshold_version": self.candidate_threshold_version,
            "evidence_sha256": self.evidence_sha256,
            "checks": self.checks,
            "metrics": self.metrics,
            "reasons": list(self.reasons),
        }


class FrozenCalibrationGate:
    """A threshold candidate must pass held-out evidence before activation."""

    def __init__(self, retrain_policy_path: str | Path):
        self.envelope = load_frozen_retrain_policy(retrain_policy_path)

    def evaluate(self, evidence_dir: str | Path) -> CalibrationDecision:
        evidence = CalibrationEvidence.load(evidence_dir)
        policy = self.envelope["policy"]
        gate = policy["calibration_gate"]
        rows = evidence.evaluation_rows
        positives = sum(bool(row["is_ood"]) for row in rows)
        negatives = len(rows) - positives
        current = _threshold_metrics(rows, float(evidence.manifest["current_threshold"]))
        candidate = _threshold_metrics(rows, float(evidence.manifest["candidate_threshold"]))
        candidate_fpr_upper = _wilson_upper(
            int(candidate["known_false_positives"]), negatives, float(gate["confidence"])
        )
        reproduced_threshold = select_ood_f1_threshold(evidence.calibration_rows)
        checks = {
            "candidate_reproduces_calibration_selection": math.isclose(
                float(evidence.manifest["candidate_threshold"]),
                reproduced_threshold,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            "minimum_known_evaluation_samples": negatives
            >= int(gate["min_evaluation_known_samples"]),
            "minimum_ood_evaluation_samples": positives >= int(gate["min_evaluation_ood_samples"]),
            "ood_f1_retained": candidate["ood_f1"]
            >= current["ood_f1"] - float(gate["max_ood_f1_drop"]),
            "known_fpr_increase": candidate["known_fpr"] - current["known_fpr"]
            <= float(gate["max_known_fpr_increase"]),
            "known_fpr_budget": candidate_fpr_upper <= float(gate["known_fpr_upper_budget"]),
        }
        metrics = {
            "current_ood_f1": current["ood_f1"],
            "candidate_ood_f1": candidate["ood_f1"],
            "current_known_fpr": current["known_fpr"],
            "candidate_known_fpr": candidate["known_fpr"],
            "candidate_known_fpr_upper": candidate_fpr_upper,
            "evaluation_known_samples": float(negatives),
            "evaluation_ood_samples": float(positives),
            "reproduced_candidate_threshold": reproduced_threshold,
        }
        return CalibrationDecision(
            accepted=all(checks.values()),
            policy_id=str(policy["policy_id"]),
            policy_sha256=str(self.envelope["policy_sha256"]),
            champion_version=str(evidence.manifest["champion_version"]),
            current_threshold_version=str(evidence.manifest["current_threshold_version"]),
            candidate_threshold_version=str(evidence.manifest["candidate_threshold_version"]),
            evidence_sha256=evidence.evidence_sha256,
            checks=checks,
            metrics=metrics,
        )


class OODThresholdStore:
    """Atomic threshold promotion with preserved history and one-step rollback."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def promote(
        self, decision: CalibrationDecision, evidence: CalibrationEvidence
    ) -> dict[str, Any]:
        if not decision.accepted:
            raise RetrainProtocolError("rejected calibration candidate cannot be promoted")
        manifest = evidence.manifest
        if decision.evidence_sha256 != evidence.evidence_sha256:
            raise RetrainProtocolError("calibration decision/evidence mismatch")
        if decision.candidate_threshold_version != str(manifest["candidate_threshold_version"]):
            raise RetrainProtocolError("calibration candidate version mismatch")
        state = self._read()
        previous = state.get("current")
        if previous is not None and (
            previous.get("threshold_version") != str(manifest["current_threshold_version"])
            or not math.isclose(
                float(previous["threshold"]),
                float(manifest["current_threshold"]),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise RetrainProtocolError(
                "calibration evidence was not evaluated against the active threshold"
            )
        current = {
            "threshold_version": decision.candidate_threshold_version,
            "threshold": float(manifest["candidate_threshold"]),
            "champion_version": decision.champion_version,
            "policy_sha256": decision.policy_sha256,
            "evidence_sha256": decision.evidence_sha256,
        }
        history = list(state.get("history", []))
        if previous is not None:
            history.append(previous)
        state = {
            "store_version": "1.0",
            "current": current,
            "previous": previous,
            "history": history,
        }
        self._write(state)
        return current

    def rollback(self) -> dict[str, Any]:
        state = self._read()
        previous = state.get("previous")
        current = state.get("current")
        if previous is None or current is None:
            raise RetrainProtocolError("no previous OOD threshold is available")
        history = list(state.get("history", []))
        if history and history[-1] == previous:
            history.pop()
        state = {
            "store_version": "1.0",
            "current": previous,
            "previous": history[-1] if history else None,
            "history": history,
        }
        self._write(state)
        return previous

    def read(self) -> dict[str, Any]:
        return self._read()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "store_version": "1.0",
                "current": None,
                "previous": None,
                "history": [],
            }
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RetrainProtocolError("OOD threshold store is invalid") from exc
        if not isinstance(value, dict):
            raise RetrainProtocolError("OOD threshold store is invalid")
        return value

    def _write(self, value: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)


def _threshold_metrics(rows: tuple[dict[str, Any], ...], threshold: float) -> dict[str, float]:
    tp = fp = fn = tn = 0
    for row in rows:
        actual = bool(row["is_ood"])
        predicted = float(row["score"]) >= threshold
        tp += int(actual and predicted)
        fp += int(not actual and predicted)
        fn += int(actual and not predicted)
        tn += int(not actual and not predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "ood_f1": f1,
        "known_fpr": fp / (fp + tn) if fp + tn else 0.0,
        "known_false_positives": float(fp),
    }


def select_ood_f1_threshold(rows: tuple[dict[str, Any], ...]) -> float:
    """Select on calibration only; ties prefer lower known FPR, then higher threshold."""
    candidates = sorted({float(row["score"]) for row in rows})
    if not candidates:
        raise RetrainProtocolError("calibration rows are required")
    ranked: list[tuple[float, float, float]] = []
    for threshold in candidates:
        metrics = _threshold_metrics(rows, threshold)
        ranked.append((metrics["ood_f1"], -metrics["known_fpr"], threshold))
    return max(ranked)[2]


def _wilson_upper(successes: int, total: int, confidence: float) -> float:
    if total <= 0:
        return 1.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = proportion + z * z / (2.0 * total)
    radius = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
    return min(1.0, (center + radius) / denominator)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrainProtocolError(f"invalid JSON file: {path}") from exc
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
        raise RetrainProtocolError(f"invalid JSONL file: {path}") from exc
    if not all(isinstance(row, dict) for row in rows):
        raise RetrainProtocolError(f"JSON objects expected: {path}")
    return rows
