from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.training.contracts import ContractError


def build_training_sensitivity_report(
    draft: dict[str, Any], observations: list[dict[str, Any]]
) -> dict[str, Any]:
    if not observations:
        raise ContractError("Stage-1 training observations are required")
    normalized: list[dict[str, Any]] = []
    covered = {name: set() for name in draft["sensitivity"]}
    for index, raw in enumerate(observations):
        row = dict(raw)
        required = {
            "replay_per_old_intent",
            "min_train_samples_per_new_intent",
            "early_stopping_patience",
            "old_validation_macro_f1",
            "new_validation_macro_f1",
            "harmonic_old_new_macro_f1",
            "promotion_passed",
            "gpu_minutes",
            "initialized_from_champion_adapter",
        }
        missing = sorted(required - set(row))
        if missing:
            raise ContractError(f"training observation {index} is missing: " + ", ".join(missing))
        for name, allowed in draft["sensitivity"].items():
            if row[name] not in allowed:
                raise ContractError(f"observation {index} has unanalyzed {name}={row[name]}")
            covered[name].add(row[name])
        old_f1 = _unit_float(row["old_validation_macro_f1"], "old_validation_macro_f1")
        new_f1 = _unit_float(row["new_validation_macro_f1"], "new_validation_macro_f1")
        expected_h = 2 * old_f1 * new_f1 / (old_f1 + new_f1) if old_f1 + new_f1 else 0.0
        if not math.isclose(float(row["harmonic_old_new_macro_f1"]), expected_h, abs_tol=1e-6):
            raise ContractError(f"observation {index} has an invalid harmonic score")
        if row["initialized_from_champion_adapter"] is not True:
            raise ContractError(f"observation {index} did not warm-start from the champion")
        if not isinstance(row["promotion_passed"], bool):
            raise ContractError(f"observation {index} promotion_passed must be boolean")
        gpu_minutes = float(row["gpu_minutes"])
        if not math.isfinite(gpu_minutes) or gpu_minutes <= 0.0:
            raise ContractError(f"observation {index} gpu_minutes must be positive")
        normalized.append(row)
    missing_coverage = [name for name, values in covered.items() if not values]
    if missing_coverage:
        raise ContractError("training sensitivity does not cover: " + ", ".join(missing_coverage))
    report = {
        "report_version": "1.0",
        "policy_id": draft["policy_id"],
        "experiment_design": "sequential_one_factor_then_shortlist",
        "observations": normalized,
        "covered_values": {name: sorted(values) for name, values in covered.items()},
    }
    report["report_sha256"] = canonical_sha256(report)
    return report


def freeze_training_policy(
    draft: dict[str, Any],
    report: dict[str, Any],
    selection: dict[str, Any],
    *,
    frozen_at: str,
) -> dict[str, Any]:
    if report.get("policy_id") != draft.get("policy_id"):
        raise ContractError("training sensitivity belongs to another policy")
    unhashed = {key: value for key, value in report.items() if key != "report_sha256"}
    if report.get("report_sha256") != canonical_sha256(unhashed):
        raise ContractError("training sensitivity hash is invalid")
    selected = selection.get("selected")
    if not isinstance(selected, dict):
        raise ContractError("training policy selection is missing")
    required = set(draft["sensitivity"])
    if required - set(selected) or any(selected.get(name) is None for name in required):
        raise ContractError("training policy selection is incomplete")
    for name, allowed in draft["sensitivity"].items():
        if selected[name] not in allowed:
            raise ContractError(f"selected {name} was not analyzed")
    matching = [
        row
        for row in report["observations"]
        if all(row[name] == selected[name] for name in required) and row["promotion_passed"] is True
    ]
    if not matching:
        raise ContractError(
            "the selected training setting has no single passing promotion observation"
        )
    policy = {
        "policy_schema_version": "1.0",
        "policy_id": draft["policy_id"],
        "status": "frozen",
        "scope": "continual_qlora",
        "frozen_at": frozen_at,
        "source_sensitivity_sha256": report["report_sha256"],
        "base_model": draft["base_model"],
        "strategy": draft["strategy"],
        "initialization": "champion_adapter",
        "hyperparameters": dict(draft["hyperparameters"]),
        "data": {
            **dict(draft["data"]),
            "replay_per_old_intent": selected["replay_per_old_intent"],
        },
        "checkpoint_selection": {
            **dict(draft["checkpoint_selection"]),
            "early_stopping_patience": selected["early_stopping_patience"],
        },
        "min_train_samples_per_new_intent": selected["min_train_samples_per_new_intent"],
    }
    return {"policy": policy, "policy_sha256": canonical_sha256(policy)}


def load_frozen_training_policy(path: str | Path) -> dict[str, Any]:
    try:
        envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError("invalid frozen training policy") from exc
    policy = envelope.get("policy") if isinstance(envelope, dict) else None
    if (
        not isinstance(policy, dict)
        or policy.get("status") != "frozen"
        or policy.get("scope") != "continual_qlora"
    ):
        raise ContractError("a frozen training policy is required")
    if envelope.get("policy_sha256") != canonical_sha256(policy):
        raise ContractError("frozen training policy hash is invalid")
    return envelope


def _unit_float(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ContractError(f"{name} must be in [0, 1]")
    return result
