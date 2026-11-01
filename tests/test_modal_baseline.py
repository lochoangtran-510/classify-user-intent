import json
from pathlib import Path

import pytest

from pipelines.benchmark_modal_runtime import run, summary, validate

PLAN = Path("configs/modal_baseline_workload.json")


def test_baseline_refuses_insufficient_credit_and_timeout_reserve():
    plan = json.loads(PLAN.read_text())
    assert validate(plan) < .25
    plan["credit_evidence"]["credit_left_displayed_usd"] = 10
    with pytest.raises(ValueError, match="budget"):
        validate(plan)
    plan = json.loads(PLAN.read_text())
    plan["dispatch_window_seconds"] = 600
    with pytest.raises(ValueError, match="reserve"):
        validate(plan)


def test_failure_is_retained_without_retry_or_secret_exception(tmp_path):
    calls = []

    def fail(text):
        calls.append(text)
        raise TimeoutError("private credential detail")

    report = run(PLAN, "configs/assistant_modal_manifest.json", tmp_path / "run", invoke=fail)
    assert len(calls) == 1 and report["errors"] == 1
    assert report["status"] == "stopped_error"
    assert "private credential detail" not in json.dumps(report)
    assert summary(report["rows"])["warm"]["count"] == 0
    assert (tmp_path / "run/plan.json").is_file()
