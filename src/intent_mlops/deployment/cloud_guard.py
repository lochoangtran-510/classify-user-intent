"""Fail-closed budget and trust checks for the bounded GCP pilot."""
from __future__ import annotations

import math
from datetime import UTC, datetime


def budget_check(policy, record, *, seconds, now=None):
    """Use gross costs, include retained resources, and never infer missing spend as zero."""
    now = now or datetime.now(UTC)
    if record.get("project") != policy["project"] or record.get("currency") != policy["currency"]:
        raise ValueError("Cost record belongs to a different project/currency")
    observed = datetime.fromisoformat(record["observed_at"])
    if observed.tzinfo is None or not 0 <= (now - observed).total_seconds() <= 86400:
        raise ValueError("Cost evidence must be timezone-aware and at most 24 hours old")
    if record.get("basis") != "gross_before_credits" or not record.get("source"):
        raise ValueError("Gross cost evidence and source required")
    keys = ("spent", "pending_cost_reserve", "retained_resource_reserve", "vm_hourly_cost",
            "session_other_cost", "vm_hours_used")
    for key in keys:
        value = record[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Missing or invalid cost component")
    if type(seconds) is not int or not 0 < seconds <= policy["max_session_seconds"]:
        raise ValueError("Session exceeds authorized duration")
    if record["vm_hours_used"] + seconds / 3600 > policy["max_total_vm_hours"]:
        raise ValueError("Total VM hour limit exceeded")
    estimate = (record["spent"] + record["pending_cost_reserve"]
                + record["retained_resource_reserve"] + record["session_other_cost"]
                + record["vm_hourly_cost"] * seconds / 3600)
    if estimate >= policy["budget_limit"]:
        raise ValueError("Pilot budget would be exhausted; do not start")
    return {"projected_total": estimate, "currency": policy["currency"],
            "remaining_reserve": policy["budget_limit"] - estimate,
            "seconds": seconds, "provider_billing_cap": False}


def verify_ci_run(run, jobs, *, repository, commit):
    if (run.get("conclusion") != "success" or run.get("status") != "completed"
            or run.get("event") not in {"push", "workflow_dispatch"}
            or run.get("head_sha") != commit
            or run.get("head_repository", {}).get("full_name") != repository
            or run.get("path") != ".github/workflows/ci.yaml"):
        raise ValueError("Select a successful trusted CPU CI run for this commit")
    required = {"cpu-tests", "docker-smoke", "secret-scan"}
    good = {job["name"] for job in jobs if job.get("conclusion") == "success"}
    if not required <= good:
        raise ValueError("Required CI jobs are missing or failed")


def storage_check(policy, objects, incoming_bytes, *, snapshots, last_backup_at=None, now=None):
    now = now or datetime.now(UTC)
    # Caller must include active, noncurrent and soft-deleted versions in this inventory.
    if any(int(obj["size"]) < 0 for obj in objects) or incoming_bytes < 0:
        raise ValueError("Invalid object size")
    total = sum(int(obj["size"]) for obj in objects) + incoming_bytes
    if total > policy["max_storage_bytes"] or snapshots >= policy["max_snapshots"]:
        raise ValueError("Storage/snapshot cap reached; review retention before upload")
    if last_backup_at is not None:
        previous = datetime.fromisoformat(last_backup_at)
        if previous.tzinfo is None or (now - previous).total_seconds() < 86400:
            raise ValueError("At most one cloud backup per rolling day")
    return total
