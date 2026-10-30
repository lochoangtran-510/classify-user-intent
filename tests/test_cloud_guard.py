import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from intent_mlops.deployment.cloud_guard import budget_check, storage_check, verify_ci_run

POLICY = json.loads(Path("configs/gcp_pilot.json").read_text())
NOW = datetime(2026, 10, 29, 2, tzinfo=UTC)


def test_gross_budget_includes_pending_storage_and_fails_closed():
    record = {"project": POLICY["project"], "currency": "VND", "observed_at": NOW.isoformat(),
              "basis": "gross_before_credits", "source": "fixture", "spent": 70000,
              "pending_cost_reserve": 1000, "retained_resource_reserve": 2000,
              "vm_hourly_cost": 2000, "session_other_cost": 500, "vm_hours_used": 10}
    assert budget_check(POLICY, record, seconds=1800, now=NOW)["projected_total"] == 74500
    for changes in ({"spent": 71000}, {"spent": None}, {"spent": float("nan")},
                    {"observed_at": "2026-10-27T00:00:00+00:00"},
                    {"basis": "net_after_credits"}, {"vm_hours_used": 20}):
        with pytest.raises(ValueError):
            budget_check(POLICY, {**record, **changes}, seconds=1800, now=NOW)
    with pytest.raises(ValueError):
        budget_check(POLICY, record, seconds=7200, now=NOW)
    affordable = {**record, "spent": 10000}
    assert budget_check(POLICY, affordable, seconds=7200, now=NOW)["projected_total"] == 17500
    with pytest.raises(ValueError, match="authorized duration"):
        budget_check(POLICY, affordable, seconds=7201, now=NOW)


def test_pr_fork_failed_or_different_commit_cannot_supply_release():
    run = {"conclusion": "success", "status": "completed", "event": "push",
           "head_sha": "a" * 40, "head_repository": {"full_name": POLICY["repository"]},
           "path": ".github/workflows/ci.yaml"}
    jobs = [{"name": name, "conclusion": "success"}
            for name in ("cpu-tests", "docker-smoke", "secret-scan")]
    verify_ci_run(run, jobs, repository=POLICY["repository"], commit="a" * 40)
    for changes in ({"event": "pull_request"}, {"head_sha": "b" * 40},
                    {"conclusion": "failure"}, {"head_repository": {"full_name": "fork/repo"}}):
        with pytest.raises(ValueError):
            verify_ci_run({**run, **changes}, jobs, repository=POLICY["repository"], commit="a" * 40)
    with pytest.raises(ValueError):
        verify_ci_run(run, jobs[:2], repository=POLICY["repository"], commit="a" * 40)


def test_storage_limits_include_retained_versions_and_repeated_dispatch():
    assert storage_check(POLICY, [{"size": 100}], 200, snapshots=1) == 300
    with pytest.raises(ValueError):
        storage_check(POLICY, [{"size": 2**30}], 1, snapshots=1)
    with pytest.raises(ValueError):
        storage_check(POLICY, [], 100, snapshots=10)
    with pytest.raises(ValueError):
        storage_check(POLICY, [], 100, snapshots=1, last_backup_at=NOW.isoformat(), now=NOW)
