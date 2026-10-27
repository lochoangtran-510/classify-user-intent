"""Exact-ID, checksum-verified review lineage; never infer membership from text similarity."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS dataset_snapshots (
 snapshot_id TEXT PRIMARY KEY, candidate_name TEXT NOT NULL, manifest_json TEXT NOT NULL,
 created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS dataset_membership (
 snapshot_id TEXT NOT NULL REFERENCES dataset_snapshots(snapshot_id),
 split TEXT NOT NULL, sample_id TEXT NOT NULL, event_id TEXT REFERENCES prediction_events(id),
 review_id TEXT REFERENCES review_queue(id), label TEXT NOT NULL, reviewed_at TEXT,
 PRIMARY KEY(snapshot_id, split, sample_id));
CREATE INDEX IF NOT EXISTS idx_membership_event ON dataset_membership(event_id);
CREATE TABLE IF NOT EXISTS lineage_candidates (
 candidate_id TEXT PRIMARY KEY, snapshot_id TEXT NOT NULL REFERENCES dataset_snapshots(snapshot_id),
 model_version TEXT NOT NULL, run_id TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS lineage_deployments (
 deployment_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES lineage_candidates(candidate_id),
 action TEXT NOT NULL, deployed_at TEXT NOT NULL, target TEXT NOT NULL);
"""


def register_snapshot(repository, directory):
    """Import a frozen training manifest, retaining external samples as explicitly unlinked.

    Locally known events must have a completed review with the same label and text.
    A validation membership never implies that the sample was used for training.
    """
    root = Path(directory).resolve()
    raw = (root / "promotion_data_manifest.json").read_bytes()
    manifest = json.loads(raw)
    snapshot_id = hashlib.sha256(raw).hexdigest()
    files = {}
    for name, digest in manifest["artifact_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Snapshot artifact escapes directory")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Snapshot artifact checksum mismatch")
        files[name] = data
    rows = []
    for split in ("train", "replay", "validation"):
        for line in files[split + ".jsonl"].decode().splitlines():
            if line.strip():
                rows.append((split, json.loads(line)))
    with repository._connect() as c:
        c.execute("BEGIN IMMEDIATE")
        if c.execute("SELECT 1 FROM dataset_snapshots WHERE snapshot_id=?", (snapshot_id,)).fetchone():
            return snapshot_id
        c.execute("INSERT INTO dataset_snapshots VALUES (?, ?, ?, ?)",
                  (snapshot_id, manifest["candidate_version"], raw.decode(), datetime.now(UTC).isoformat()))
        for split, row in rows:
            # Prefer an explicit event ID; never join on content or oracle labels.
            event_id = row.get("event_id", row["sample_id"])
            event = c.execute("SELECT text FROM prediction_events WHERE id=?", (event_id,)).fetchone()
            review = None
            if event:
                review = c.execute("SELECT * FROM review_queue WHERE event_id=? AND status='REVIEWED' ORDER BY reviewed_at DESC LIMIT 1", (event_id,)).fetchone()
                if (not review or (review["resolved_label"] or review["human_label"]) != row["label"]
                        or event["text"].strip() != row["text"].strip()):
                    raise ValueError("Snapshot sample does not match a completed review")
            elif row.get("event_id"):
                raise ValueError("Explicit snapshot event_id is missing")
            c.execute("INSERT INTO dataset_membership VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (snapshot_id, split, row["sample_id"], event_id if event else None,
                       review["id"] if review else None, row["label"], review["reviewed_at"] if review else None))
    return snapshot_id


def record_candidate(repository, snapshot_id, model):
    # run_id disambiguates independent registries that both number versions from 1.
    candidate_id = model.run_id
    with repository._connect() as c:
        existing = c.execute("SELECT * FROM lineage_candidates WHERE candidate_id=?", (candidate_id,)).fetchone()
        if existing:
            if existing["snapshot_id"] != snapshot_id or existing["model_version"] != model.version:
                raise ValueError("Candidate lineage conflicts with existing record")
        else:
            c.execute("INSERT INTO lineage_candidates VALUES (?, ?, ?, ?, ?)",
                      (candidate_id, snapshot_id, model.version, model.run_id, datetime.now(UTC).isoformat()))
    return candidate_id


def record_deployment(repository, deployment, *, target, action="PROMOTED"):
    if action not in {"PROMOTED", "ROLLED_BACK"}:
        raise ValueError("Invalid deployment action")
    with repository._connect() as c:
        candidate = c.execute("SELECT candidate_id FROM lineage_candidates WHERE run_id=? AND model_version=?",
                             (deployment["run_id"], deployment["model_version"])).fetchone()
        if candidate is None:
            return False  # Legacy deployment: no fabricated training lineage.
        values = [candidate[0], action, deployment["deployed_at"], str(target)]
        key = hashlib.sha256(json.dumps(values).encode()).hexdigest()
        c.execute("INSERT OR IGNORE INTO lineage_deployments VALUES (?, ?, ?, ?, ?)", (key, *values))
    return True


def event_lineage(c, event_id):
    if not event_id:
        return {"status": "UNLINKED", "reviews": [], "snapshots": []}
    reviews = [dict(r) for r in c.execute("SELECT id, status, human_label, review_result, reviewed_at FROM review_queue WHERE event_id=? ORDER BY created_at,id", (event_id,))]
    decisions = []
    if c.execute("SELECT 1 FROM sqlite_master WHERE name='review_decision_audit'").fetchone():
        decisions = [dict(d) for d in c.execute("SELECT reviewer_id,label,result,reviewed_at FROM review_decision_audit WHERE event_id=? ORDER BY reviewed_at", (event_id,))]
    proposals = []
    for table, label in (("assistant_activity_feedback", "proposed_intent"), ("support_label_feedback", "to_label")):
        if c.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            proposals.extend({"source": table, **dict(p)} for p in c.execute(
                f"SELECT id,review_id,{label} AS proposed_label,status,created_at FROM {table} WHERE event_id=? ORDER BY created_at,id", (event_id,)))
    snapshots = []
    for row in c.execute("""SELECT m.snapshot_id,m.split,m.sample_id,m.label,m.review_id,m.reviewed_at,
        s.candidate_name FROM dataset_membership m JOIN dataset_snapshots s USING(snapshot_id)
        WHERE m.event_id=? ORDER BY m.snapshot_id,m.split,m.sample_id""", (event_id,)):
        item = dict(row)
        item["training_member"] = row["split"] in {"train", "replay"}
        item["candidates"] = []
        for candidate in c.execute("SELECT * FROM lineage_candidates WHERE snapshot_id=? ORDER BY created_at,candidate_id", (row["snapshot_id"],)):
            record = dict(candidate)
            record["deployments"] = [dict(d) for d in c.execute("SELECT action,deployed_at,target FROM lineage_deployments WHERE candidate_id=? ORDER BY deployed_at,deployment_id", (candidate["candidate_id"],))]
            item["candidates"].append(record)
        snapshots.append(item)
    return {"event_id": event_id, "status": "IN_SNAPSHOT" if snapshots else "NO_RECORDED_MEMBERSHIP",
            "coverage": "registered_snapshots_only", "proposals": proposals, "decisions": decisions, "reviews": reviews, "snapshots": snapshots}


def membership_summary(c):
    exists = c.execute("SELECT 1 FROM sqlite_master WHERE name='dataset_membership'").fetchone()
    if not exists:
        return {"status": "LEGACY_SCHEMA", "coverage": "unknown"}
    return {"status": "TRACKED", "coverage": "registered_snapshots_only",
            "snapshots": c.execute("SELECT COUNT(*) FROM dataset_snapshots").fetchone()[0],
            "reviewed_events": c.execute("SELECT COUNT(DISTINCT event_id) FROM review_queue WHERE status='REVIEWED'").fetchone()[0],
            "reviewed_events_in_training": c.execute("SELECT COUNT(DISTINCT event_id) FROM dataset_membership WHERE review_id IS NOT NULL AND split IN ('train','replay')").fetchone()[0],
            "members": [dict(zip(("split", "linked_review", "count"), row, strict=True)) for row in c.execute(
                "SELECT split,review_id IS NOT NULL,COUNT(*) FROM dataset_membership GROUP BY 1,2 ORDER BY 1,2")]}
