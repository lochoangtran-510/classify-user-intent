"""Bounded, opt-in baseline of the existing Modal runtime; no app/database writes."""
from __future__ import annotations

import argparse
import json
import math
import platform
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from intent_mlops.assistant.catalog import route_request
from intent_mlops.assistant.operations import atomic_json, sha256
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway


def validate(plan):
    requests = len(plan["samples"]) * plan["repetitions"]
    if not 1 <= requests <= plan["max_requests"] <= 100 or plan["concurrency"] != 1:
        raise ValueError("Only a bounded sequential baseline is supported")
    dispatch, timeout, total = (plan[k] for k in
                               ("dispatch_window_seconds", "request_timeout_seconds", "max_elapsed_seconds"))
    if not 0 < dispatch <= total <= 600 or not 0 < timeout <= 120:
        raise ValueError("Invalid time limits")
    if dispatch + timeout + plan["reserved_tail_seconds"] > total:
        raise ValueError("Missing timeout/scaledown reserve")
    estimate = total * plan["conservative_compute_usd_per_second"] + plan["reserve_misc_usd"]
    credit = plan["credit_evidence"]
    if estimate > plan["planned_spend_ceiling_usd"] or (
        credit["credit_left_displayed_usd"] - plan["planned_spend_ceiling_usd"] < credit["reserve_usd"]
    ):
        raise ValueError("Insufficient budget/reserve")
    return estimate


def summary(rows):
    result = {}
    for kind in ("cold", "warm"):
        group = [r for r in rows if r.get("status") == "ok" and r["raw"]["cold_start"] == (kind == "cold")]
        stats = {"count": len(group)}
        for metric in ("round_trip_ms", "server_latency_ms", "model_load_ms", "non_model_residual_ms"):
            values = sorted(r[metric] for r in group)
            stats[metric] = ({"p50": values[math.ceil(.50 * len(values)) - 1],
                              "p95": values[math.ceil(.95 * len(values)) - 1]} if values else None)
        result[kind] = stats
    return result


def run(plan_path, manifest, output, *, invoke=None):
    plan_path, manifest, output = map(Path, (plan_path, manifest, output))
    plan = json.loads(plan_path.read_text())
    estimate = validate(plan)
    if sha256(manifest) != plan["manifest_sha256"]:
        raise ValueError("Manifest differs from locked plan")
    output.mkdir(parents=True, exist_ok=False)
    # Persist the exact workload before making any GPU call.
    atomic_json(output / "plan.json", plan)
    report = {"schema": "luma-modal-runtime-baseline-v1", "status": "running",
              "started_at": datetime.now(UTC).isoformat(), "plan_sha256": sha256(plan_path),
              "manifest_sha256": sha256(manifest), "collector_sha256": sha256(__file__),
              "client_platform": platform.platform(), "conservative_cost_estimate_usd": estimate,
              "quantile_method": "nearest rank", "queue_ms": None,
              "limits": plan["limits"], "rows": []}
    atomic_json(output / "report.json", report)
    gateway = ModalPrototypeGateway(manifest, plan["modal_app"], timeout_seconds=plan["request_timeout_seconds"])
    started = perf_counter()
    if invoke is None:
        import modal
        remote = modal.Cls.from_name(plan["modal_app"], "V0Classifier", environment_name="main")()
        gateway._remote = remote
        stats = remote.predict.get_current_stats()
        report["before_stats"] = {k: getattr(stats, k) for k in ("backlog", "num_total_runners", "num_running_inputs")}
        if stats.backlog or stats.num_running_inputs or stats.num_total_runners > 1:
            report["status"] = "blocked_existing_load"
            atomic_json(output / "report.json", report)
            return report
        invoke = gateway._invoke
    for repeat in range(plan["repetitions"]):
        for sample in plan["samples"]:
            if perf_counter() - started >= plan["dispatch_window_seconds"]:
                report["status"] = "stopped_time_budget"
                break
            row = {"id": sample["id"], "repeat": repeat, "stratum": sample["stratum"]}
            call_started = perf_counter()
            try:
                raw = invoke(sample["text"])
                elapsed = (perf_counter() - call_started) * 1000
                # Reuse production contract validation without another remote call.
                checker = ModalPrototypeGateway(manifest, invoke=lambda _, result=raw: result)
                prediction = checker.predict(sample["text"])
                if "T4" not in raw["gpu"] or not math.isfinite(raw["model_load_ms"]) or raw["model_load_ms"] < 0:
                    raise ValueError("Unexpected GPU or load timing")
                rejected = raw["ood_score"] >= raw["threshold"]
                routing = route_request(SimpleNamespace(prediction=prediction, is_ood=rejected))
                row.update(status="ok", raw=raw, round_trip_ms=elapsed,
                           server_latency_ms=raw["server_latency_ms"],
                           model_load_ms=raw["model_load_ms"] if raw["cold_start"] else 0,
                           non_model_residual_ms=elapsed - raw["server_latency_ms"],
                           reject=rejected, routing=routing)
            except Exception as exc:  # noqa: BLE001 -- retain failure type, never SDK credential details
                row.update(status="error", error_type=type(exc).__name__,
                           round_trip_ms=(perf_counter() - call_started) * 1000)
                report["status"] = "stopped_error"
            report["rows"].append(row)
            atomic_json(output / "report.json", report)
            if report["status"] != "running":
                break
        if report["status"] != "running":
            break
    if report["status"] == "running":
        report["status"] = "completed"
    report.update(completed_at=datetime.now(UTC).isoformat(), elapsed_seconds=perf_counter() - started,
                  summary=summary(report["rows"]),
                  errors=sum(r["status"] != "ok" for r in report["rows"]))
    atomic_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.live:
        parser.error("--live is required for paid inference")
    result = run(args.plan, args.manifest, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    raise SystemExit(0 if result["status"] == "completed" else 1)
