"""Meaningful negative gates: drift, missing outputs, budget and stale credit."""
import copy
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from pipelines.luma_m7 import compare, validate_plan

PLAN = Path("docs/evidence/luma-m7-20261030/plan.json")
MANIFEST = Path("configs/assistant_modal_manifest.json")


def locked():
    return json.loads(PLAN.read_text())


def fixture_rows(plan):
    manifest = json.loads(MANIFEST.read_text())
    raw = {"known_label": "calculator", "explicit_oos_score": .01,
           "ood_score": .05, "server_latency_ms": 100, "cold_start": False,
           "prediction_source": "live_modal_gpu", "manifest_sha256": plan["manifest_sha256"],
           **{k: manifest[k] for k in ("model_version", "schema_version", "threshold")}}
    return [{"id": sample["id"], "status": "ok", "raw": copy.deepcopy(raw)}
            for sample in plan["samples"]]


def test_locked_plan_covers_both_threshold_sides_and_reserves_tail():
    plan = locked()
    now = datetime.fromisoformat(plan["credit"]["observed_at"])
    assert validate_plan(plan, MANIFEST, now=now) <= 1
    near = [s for s in plan["samples"] if "threshold_margin" in s]
    assert any(-1e-4 < s["threshold_margin"] < 0 for s in near)
    assert any(0 < s["threshold_margin"] < 1e-4 for s in near)
    plan["client_deadline_seconds"] = plan["max_elapsed_seconds"]
    with pytest.raises(ValueError, match="limits"):
        validate_plan(plan, MANIFEST, now=now)


@pytest.mark.parametrize("field,value", [("remaining_usd", 10), ("workspace_used_usd", 20)])
def test_budget_refuses_dispatch(field, value):
    plan = locked()
    plan["credit"][field] = value
    with pytest.raises(ValueError, match="budget"):
        validate_plan(plan, MANIFEST, now=datetime.fromisoformat(plan["credit"]["observed_at"]))


def test_stale_credit_refuses_dispatch():
    plan = locked()
    now = datetime.fromisoformat(plan["credit"]["observed_at"]) + timedelta(days=2)
    with pytest.raises(ValueError, match="Credit"):
        validate_plan(plan, MANIFEST, now=now)


def test_full_identical_output_passes_but_missing_and_reordered_samples_do_not():
    plan = locked()
    rows = fixture_rows(plan)
    assert compare(plan, rows, copy.deepcopy(rows), MANIFEST)["passed"]
    assert not compare(plan, rows, rows[:-1], MANIFEST)["passed"]
    assert not compare(plan, rows, list(reversed(rows)), MANIFEST)["passed"]


@pytest.mark.parametrize("field,value", [
    ("explicit_oos_score", .0102), ("ood_score", .0502),
    ("known_label", "balance"), ("threshold", .3), ("ood_score", float("nan")),
    ("manifest_sha256", "bad"),
])
def test_changed_scores_labels_threshold_and_identity_block_replacement(field, value):
    plan = locked()
    before = fixture_rows(plan)
    after = copy.deepcopy(before)
    after[0]["raw"][field] = value
    assert not compare(plan, before, after, MANIFEST)["passed"]


def test_reject_flip_blocks_even_within_numeric_tolerance():
    plan = locked()
    before = fixture_rows(plan)
    before[0]["raw"]["ood_score"] = plan["threshold"] - 1e-5
    after = copy.deepcopy(before)
    after[0]["raw"]["ood_score"] = plan["threshold"] + 1e-5
    assert not compare(plan, before, after, MANIFEST)["passed"]
    del after[0]["raw"]["explicit_oos_score"]
    assert not compare(plan, before, after, MANIFEST)["passed"]


@pytest.mark.parametrize("prior_spend", [.1, float("nan"), -1])
def test_previous_attempts_cannot_reset_total_budget(prior_spend):
    plan = locked()
    plan["prior_observed_workspace_delta_usd"] = prior_spend
    plan["total_m7_ceiling_usd"] = 1
    with pytest.raises(ValueError, match="Cumulative M7 budget"):
        validate_plan(plan, MANIFEST, now=datetime.fromisoformat(plan["credit"]["observed_at"]))
