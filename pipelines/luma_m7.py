"""Offline contract and parity gates for the bounded M7 experiment."""
from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from intent_mlops.assistant.catalog import route_request
from intent_mlops.assistant.operations import sha256
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway


def validate_plan(plan: dict, manifest: Path, *, now: datetime | None = None) -> float:
    now = now or datetime.now(UTC)
    credit = plan["credit"]
    observed = datetime.fromisoformat(credit["observed_at"])
    if (now.strftime("%Y-%m") != credit["period"]
            or not 0 <= (now - observed).total_seconds() <= 86400):
        raise ValueError("Credit evidence is stale or belongs to another billing period")
    numeric = [plan[k] for k in ("absolute_score_tolerance", "max_elapsed_seconds",
                                "planned_spend_ceiling_usd", "conservative_usd_per_second",
                                "misc_reserve_usd")]
    numeric += [credit[k] for k in ("remaining_usd", "workspace_used_usd", "reserve_usd",
                                    "workspace_stop_usd")]
    if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in numeric):
        raise ValueError("Invalid finite limits")
    if (sha256(manifest) != plan["manifest_sha256"]
            or json.loads(manifest.read_text())["threshold"] != plan["threshold"]):
        raise ValueError("Frozen manifest changed")
    samples = plan["samples"]
    ids = [s["id"] for s in samples]
    if (not samples or len(ids) != len(set(ids))
            or not all(isinstance(s["text"], str) and s["text"].strip() for s in samples)
            or not len(samples) * 2 <= plan["max_requests"] <= 100):
        raise ValueError("Invalid locked sample inventory")
    if not {"near_threshold_accept", "near_threshold_reject"} <= {
        s["stratum"] for s in samples
    }:
        raise ValueError("Both sides of threshold are required")
    if (plan["gpu"] != "T4" or plan["max_gpu_pools"] != 1
            or plan["automatic_retries"] != 0
            or not 0 < plan["absolute_score_tolerance"] <= 1e-4
            or not 0 < plan["max_elapsed_seconds"] <= 1800
            or plan["client_deadline_seconds"] + plan["reserved_remote_tail_seconds"]
            > plan["max_elapsed_seconds"]
            or plan["planned_spend_ceiling_usd"] > 1):
        raise ValueError("Experiment exceeds M7 limits")
    estimate = (plan["max_elapsed_seconds"] * plan["conservative_usd_per_second"]
                + plan["misc_reserve_usd"])
    ceiling = plan["planned_spend_ceiling_usd"]
    prior_spend = plan.get("prior_observed_workspace_delta_usd", 0)
    total_ceiling = plan.get("total_m7_ceiling_usd", 1)
    if (isinstance(prior_spend, bool) or not math.isfinite(prior_spend) or prior_spend < 0
            or isinstance(total_ceiling, bool) or not math.isfinite(total_ceiling)
            or not 0 < total_ceiling <= 1 or prior_spend + ceiling > total_ceiling):
        raise ValueError("Cumulative M7 budget exhausted or invalid")
    if (estimate > ceiling or credit["remaining_usd"] - ceiling < credit["reserve_usd"]
            or credit["workspace_used_usd"] + ceiling > credit["workspace_stop_usd"]):
        raise ValueError("Insufficient budget or reserve")
    return estimate


def decision(raw: dict, manifest: Path) -> dict:
    prediction = ModalPrototypeGateway(manifest, invoke=lambda _: raw).predict("parity")
    reject = raw["ood_score"] >= raw["threshold"]
    return {"known_label": raw["known_label"], "reject": reject,
            "routing": route_request(SimpleNamespace(prediction=prediction, is_ood=reject))}


def compare(plan: dict, baseline: list[dict], candidate: list[dict], manifest: Path) -> dict:
    expected = [sample["id"] for sample in plan["samples"]]
    if ([r.get("id") for r in baseline] != expected
            or [r.get("id") for r in candidate] != expected):
        return {"passed": False, "reason": "incomplete_or_reordered_samples"}
    rows = []
    for before, after in zip(baseline, candidate, strict=True):
        row = {"id": before["id"], "passed": False}
        try:
            if before["status"] != "ok" or after["status"] != "ok":
                raise ValueError("Failed inference")
            left, right = before["raw"], after["raw"]
            left_decision, right_decision = decision(left, manifest), decision(right, manifest)
            deltas = {key: abs(left[key] - right[key])
                      for key in ("explicit_oos_score", "ood_score")}
            row.update(deltas=deltas, baseline=left_decision, candidate=right_decision,
                       passed=left_decision == right_decision and all(
                           d <= plan["absolute_score_tolerance"] for d in deltas.values()))
        except (ValueError, KeyError, TypeError, RuntimeError):
            row["reason"] = "missing_or_invalid_detector_output"
        rows.append(row)
    return {"passed": all(r["passed"] for r in rows), "rows": rows,
            "failed_samples": sum(not r["passed"] for r in rows),
            "tolerance": plan["absolute_score_tolerance"]}
