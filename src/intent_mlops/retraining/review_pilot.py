"""Local measurement helpers for human review. No labels enter training here."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def load_tasks(directory: Path) -> tuple[list[dict], list[str], str]:
    payload = (directory / "tasks.jsonl").read_bytes()
    tasks = [json.loads(line) for line in payload.splitlines() if line.strip()]
    ids = [r["task_id"] for r in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Pilot task IDs must be unique")
    if any("reference_label" in r or "resolved_label" in r or "true_label" in r for r in tasks):
        raise ValueError("Reference labels must not be passed to the reviewer UI")
    if any(r["condition"] not in {"blind", "assisted"} for r in tasks):
        raise ValueError("Unknown pilot condition")
    labels = json.loads((directory / "labels.json").read_text())["labels"]
    return tasks, labels, hashlib.sha256(payload).hexdigest()


def append_review(path: Path, *, tasks: list[dict], tasks_sha256: str, record: dict) -> None:
    task = next((r for r in tasks if r["task_id"] == record.get("task_id")), None)
    if task is None or task["condition"] != record.get("condition"):
        raise ValueError("Response does not match an assigned task")
    seconds = record.get("active_seconds")
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Measured review time must be finite and positive")
    if not record.get("reviewer_id", "").strip() or not record.get("selected_label"):
        raise ValueError("Reviewer and decision are required")
    existing = (
        [json.loads(line) for line in path.read_text().splitlines() if line]
        if path.exists()
        else []
    )
    if any(r["tasks_sha256"] != tasks_sha256 for r in existing):
        raise ValueError("Session task source changed")
    if any(r["task_id"] == task["task_id"] for r in existing):
        raise ValueError("Task already completed in this session")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({**record, "tasks_sha256": tasks_sha256}, ensure_ascii=False) + "\n"
        )


def summarize_reviews(
    tasks: list[dict], references: list[dict], records: list[dict], tasks_sha256: str
) -> dict:
    task_by_id = {r["task_id"]: r for r in tasks}
    gold = {r["task_id"]: r["reference_label"] for r in references}
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for record in records:
        key = (record["reviewer_id"], record["task_id"])
        if key in seen:
            raise ValueError("A reviewer answered the same task more than once")
        seen.add(key)
        task = task_by_id.get(record["task_id"])
        if (
            task is None
            or record["tasks_sha256"] != tasks_sha256
            or record["condition"] != task["condition"]
        ):
            raise ValueError("Measurement does not match frozen pilot tasks")
        if record["active_seconds"] <= 0 or not math.isfinite(record["active_seconds"]):
            raise ValueError("Invalid measured duration")
        grouped[record["condition"]].append(record)
    conditions = {}
    for condition, rr in grouped.items():
        resolved = [r for r in rr if r["selected_label"] != "__ambiguous__"]
        wrong_suggestions = [
            r for r in rr if task_by_id[r["task_id"]]["suggested_label"] != gold[r["task_id"]]
        ]
        conditions[condition] = {
            "responses": len(rr),
            "median_active_seconds": median(r["active_seconds"] for r in rr),
            "mean_active_seconds": mean(r["active_seconds"] for r in rr),
            "ambiguous_responses": len(rr) - len(resolved),
            "agreement_with_reference_count": sum(
                r["selected_label"] == gold[r["task_id"]] for r in resolved
            ),
            "resolved_responses": len(resolved),
            "incorrect_suggestion_tasks": len(wrong_suggestions),
            "incorrect_suggestions_corrected": sum(
                r["selected_label"] == gold[r["task_id"]] for r in wrong_suggestions
            ),
        }
    per_task: dict[str, list[str]] = defaultdict(list)
    for r in records:
        per_task[r["task_id"]].append(r["selected_label"])
    shared = [labels for labels in per_task.values() if len(labels) > 1]
    return {
        "human_responses": len(records),
        "reviewers": len({r["reviewer_id"] for r in records}),
        "conditions": conditions,
        "multi_reviewer_tasks": len(shared),
        "multi_reviewer_disagreement_tasks": sum(len(set(labels)) > 1 for labels in shared),
        "timing_status": "measured" if records else "awaiting_human_review",
        "traffic_representative": False,
        "automatic_label_acceptance_validated": False,
        "reference_source": "historical_oracle_not_an_independent_new_human_gold_set",
    }
