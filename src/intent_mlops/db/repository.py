from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from time import time
from typing import Any
from uuid import uuid4

from intent_mlops.domain import (
    MonitoringMetrics,
    PredictionEvent,
    PredictionResult,
    RegisteredModel,
)
from intent_mlops.idempotency import IdempotencyConflict, PredictionInProgress
from intent_mlops.ops.telemetry import SCHEMA as METRICS_SCHEMA
from intent_mlops.ops.telemetry import DBMetrics, ObservedConnection
from intent_mlops.retraining.lineage import SCHEMA as LINEAGE_SCHEMA
from intent_mlops.retraining.review_selection import ReviewSelection

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS prediction_events (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    text TEXT NOT NULL,
    model_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    predicted_domain TEXT NOT NULL,
    predicted_intent TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities_json TEXT NOT NULL,
    ood_score REAL NOT NULL,
    is_ood INTEGER NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'PENDING'
);

CREATE INDEX IF NOT EXISTS idx_prediction_events_timestamp
ON prediction_events(timestamp);

CREATE INDEX IF NOT EXISTS idx_prediction_events_model_version
ON prediction_events(model_version);

CREATE TABLE IF NOT EXISTS prediction_requests (
    idempotency_key TEXT PRIMARY KEY,
    request_hash TEXT NOT NULL,
    owner_token TEXT NOT NULL,
    lease_expires_at REAL NOT NULL,
    event_id TEXT UNIQUE,
    response_json TEXT,
    FOREIGN KEY(event_id) REFERENCES prediction_events(id),
    CHECK ((event_id IS NULL AND response_json IS NULL)
        OR (event_id IS NOT NULL AND response_json IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS review_queue (
    id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    cluster_id TEXT,
    human_label TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TEXT NOT NULL,
    reviewed_at TEXT,
    selection_stratum TEXT NOT NULL DEFAULT 'DISCOVERY',
    inclusion_probability REAL,
    review_result TEXT,
    resolved_label TEXT,
    FOREIGN KEY(event_id) REFERENCES prediction_events(id)
);

CREATE INDEX IF NOT EXISTS idx_review_queue_status ON review_queue(status);
CREATE INDEX IF NOT EXISTS idx_review_queue_status_created
ON review_queue(status, created_at, id);

CREATE TABLE IF NOT EXISTS intent_schema (
    intent_id INTEGER NOT NULL,
    intent_name TEXT NOT NULL,
    domain TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY(intent_id, schema_version)
);

CREATE TABLE IF NOT EXISTS drift_windows (
    window_id TEXT PRIMARY KEY,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    ood_rate REAL NOT NULL,
    mean_confidence REAL NOT NULL,
    predicted_intent_distribution_json TEXT NOT NULL,
    covariate_drift_score REAL,
    change_point INTEGER NOT NULL,
    performance_drop REAL,
    trigger_status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS retrain_jobs (
    job_id TEXT PRIMARY KEY,
    trigger_reason TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    model_parent TEXT NOT NULL,
    strategy TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    external_job_id TEXT,
    error_message TEXT,
    retrain_decision_id TEXT,
    retrain_evidence_sha256 TEXT,
    retrain_policy_sha256 TEXT,
    retrain_payload_sha256 TEXT
);

CREATE INDEX IF NOT EXISTS idx_retrain_jobs_status ON retrain_jobs(status);

CREATE TABLE IF NOT EXISTS model_versions (
    model_version TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    artifact_uri TEXT NOT NULL,
    dataset_version TEXT,
    schema_version TEXT,
    parent_version TEXT,
    macro_f1 REAL NOT NULL,
    old_f1 REAL NOT NULL,
    new_f1 REAL NOT NULL,
    ood_auroc REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class SQLiteRepository:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.db_metrics = DBMetrics()

    def _connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, factory=ObservedConnection)
        connection.observer = self.db_metrics
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(SCHEMA_SQL + LINEAGE_SCHEMA + METRICS_SCHEMA)
            self._ensure_column(connection, "prediction_events", "latency_ms", "REAL")
            self._ensure_column(connection, "prediction_events", "server_latency_ms", "REAL")
            self._ensure_column(connection, "prediction_events", "cold_start", "INTEGER")
            self._ensure_column(connection, "retrain_jobs", "retrain_decision_id", "TEXT")
            self._ensure_column(connection, "retrain_jobs", "retrain_evidence_sha256", "TEXT")
            self._ensure_column(connection, "retrain_jobs", "retrain_policy_sha256", "TEXT")
            self._ensure_column(connection, "retrain_jobs", "retrain_payload_sha256", "TEXT")
            self._ensure_column(
                connection,
                "review_queue",
                "selection_stratum",
                "TEXT NOT NULL DEFAULT 'DISCOVERY'",
            )
            self._ensure_column(connection, "review_queue", "inclusion_probability", "REAL")
            self._ensure_column(connection, "review_queue", "review_result", "TEXT")
            self._ensure_column(connection, "review_queue", "resolved_label", "TEXT")

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection, table: str, column: str, data_type: str
    ) -> None:
        columns = {
            str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {data_type}")

    def claim_prediction_request(
        self, key: str, request_hash: str, *, lease_seconds: float = 600,
    ) -> tuple[str | None, PredictionEvent | None]:
        """Reserve briefly in SQLite; inference runs after this transaction commits.

        Expired owners may be replaced, but their tokens can no longer commit.
        Completed receipts are kept for the lifetime of this database.
        """
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM prediction_requests WHERE idempotency_key = ?", (key,),
            ).fetchone()
            now = time()
            if row is not None:
                if row["request_hash"] != request_hash:
                    raise IdempotencyConflict("Idempotency key reused with different input")
                if row["response_json"] is not None:
                    value = json.loads(row["response_json"])
                    prediction = PredictionResult(**value.pop("prediction"))
                    return None, PredictionEvent(prediction=prediction, **value)
                if row["lease_expires_at"] > now:
                    raise PredictionInProgress("Prediction is still processing; retry with the same key")
            owner = uuid4().hex
            connection.execute(
                """INSERT INTO prediction_requests (
                    idempotency_key, request_hash, owner_token, lease_expires_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO UPDATE SET
                    owner_token = excluded.owner_token,
                    lease_expires_at = excluded.lease_expires_at""",
                (key, request_hash, owner, now + lease_seconds),
            )
        return owner, None

    def completed_prediction_request(self, key: str, request_hash: str):
        with self._connect() as connection:
            row = connection.execute("SELECT request_hash, response_json FROM prediction_requests WHERE idempotency_key=?", (key,)).fetchone()
        if row is not None:
            if row["request_hash"] != request_hash:
                raise IdempotencyConflict("Idempotency key reused with different input")
            if row["response_json"]:
                value = json.loads(row["response_json"])
                return PredictionEvent(prediction=PredictionResult(**value.pop("prediction")), **value)
        return None

    def release_prediction_request(self, key: str, owner: str) -> None:
        """Release a failed attempt without touching completed or reassigned requests."""
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM prediction_requests WHERE idempotency_key = ? "
                "AND owner_token = ? AND response_json IS NULL", (key, owner),
            )

    def save_prediction(
        self, event: PredictionEvent, *, review_reason: str | None = None,
        request_key: str | None = None, request_owner: str | None = None,
    ) -> None:
        """Commit event, optional review and completed receipt in one transaction."""
        if (request_key is None) != (request_owner is None):
            raise ValueError("request_key and request_owner must be supplied together")
        with self._connect() as connection:
            if request_key is not None:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM prediction_requests WHERE idempotency_key = ?", (request_key,),
                ).fetchone()
                if (row is None or row["owner_token"] != request_owner
                        or row["response_json"] is not None or row["lease_expires_at"] <= time()):
                    raise PredictionInProgress("Prediction ownership expired; retry with the same key")
            connection.execute(
                """
                INSERT INTO prediction_events (
                    id, timestamp, text, model_version, schema_version,
                    predicted_domain, predicted_intent, confidence,
                    probabilities_json, ood_score, is_ood, review_status,
                    latency_ms, server_latency_ms, cold_start
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.timestamp,
                    event.text,
                    event.prediction.model_version,
                    event.prediction.schema_version,
                    event.prediction.predicted_domain,
                    event.prediction.predicted_intent,
                    event.prediction.confidence,
                    json.dumps(event.prediction.probabilities, sort_keys=True),
                    event.ood_score,
                    int(event.is_ood),
                    event.review_status,
                    event.prediction.latency_ms or None,
                    event.prediction.server_latency_ms,
                    event.prediction.cold_start,
                ),
            )
            if review_reason is not None:
                self._enqueue_review(
                    connection,
                    str(uuid4()),
                    event.event_id,
                    review_reason,
                    event.timestamp,
                )
            if request_key is not None:
                connection.execute(
                    "UPDATE prediction_requests SET event_id = ?, response_json = ? "
                    "WHERE idempotency_key = ? AND owner_token = ?",
                    (event.event_id, json.dumps(asdict(event), sort_keys=True),
                     request_key, request_owner),
                )

    def enqueue_review(
        self,
        review_id: str,
        event_id: str,
        reason: str,
        created_at: str,
        *,
        selection_stratum: str = "DISCOVERY",
        inclusion_probability: float | None = None,
    ) -> None:
        with self._connect() as connection:
            self._enqueue_review(
                connection, review_id, event_id, reason, created_at,
                selection_stratum=selection_stratum,
                inclusion_probability=inclusion_probability,
            )

    @staticmethod
    def _enqueue_review(
        connection: sqlite3.Connection,
        review_id: str,
        event_id: str,
        reason: str,
        created_at: str,
        *,
        selection_stratum: str = "DISCOVERY",
        inclusion_probability: float | None = None,
    ) -> None:
        connection.execute(
            """
            INSERT INTO review_queue (
                id, event_id, reason, status, created_at,
                selection_stratum, inclusion_probability
            ) VALUES (?, ?, ?, 'PENDING', ?, ?, ?)
            """,
            (review_id, event_id, reason, created_at, selection_stratum, inclusion_probability),
        )
        connection.execute(
            "UPDATE prediction_events SET review_status = 'QUEUED' WHERE id = ?",
            (event_id,),
        )

    def list_prediction_events(self, limit: int = 100) -> list[PredictionEvent]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM prediction_events ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()

        events = []
        for row in reversed(rows):
            prediction = PredictionResult(
                predicted_domain=row["predicted_domain"],
                predicted_intent=row["predicted_intent"],
                confidence=float(row["confidence"]),
                probabilities=json.loads(row["probabilities_json"]),
                model_version=row["model_version"],
                schema_version=row["schema_version"],
                latency_ms=row["latency_ms"],
                server_latency_ms=row["server_latency_ms"],
                cold_start=bool(row["cold_start"]) if row["cold_start"] is not None else None,
            )
            events.append(
                PredictionEvent(
                    event_id=row["id"],
                    timestamp=row["timestamp"],
                    text=row["text"],
                    prediction=prediction,
                    ood_score=float(row["ood_score"]),
                    is_ood=bool(row["is_ood"]),
                    review_status=row["review_status"],
                )
            )
        return events

    def list_prediction_events_after(
        self,
        *,
        model_version: str,
        after_rowid: int = 0,
        limit: int = 250,
    ) -> list[tuple[int, PredictionEvent]]:
        """Read non-overlapping prediction events in strict insertion order for one champion."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT rowid AS _rowid, * FROM prediction_events "
                "WHERE model_version = ? AND rowid > ? ORDER BY rowid ASC LIMIT ?",
                (model_version, after_rowid, limit),
            ).fetchall()

        results: list[tuple[int, PredictionEvent]] = []
        for row in rows:
            prediction = PredictionResult(
                predicted_domain=row["predicted_domain"],
                predicted_intent=row["predicted_intent"],
                confidence=float(row["confidence"]),
                probabilities=json.loads(row["probabilities_json"]),
                model_version=row["model_version"],
                schema_version=row["schema_version"],
                latency_ms=row["latency_ms"],
                server_latency_ms=row["server_latency_ms"],
                cold_start=bool(row["cold_start"]) if row["cold_start"] is not None else None,
            )
            results.append(
                (
                    int(row["_rowid"]),
                    PredictionEvent(
                        event_id=row["id"],
                        timestamp=row["timestamp"],
                        text=row["text"],
                        prediction=prediction,
                        ood_score=float(row["ood_score"]),
                        is_ood=bool(row["is_ood"]),
                        review_status=row["review_status"],
                    ),
                )
            )
        return results

    def list_reviewed_records(
        self,
        *,
        model_version: str | None = None,
        review_result: str | None = None,
        event_ids: list[str] | tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Read completed review_queue rows joined with prediction_events."""
        clauses = ["q.status = 'REVIEWED'"]
        params: list[Any] = []
        if model_version is not None:
            clauses.append("e.model_version = ?")
            params.append(model_version)
        if review_result is not None:
            clauses.append("q.review_result = ?")
            params.append(review_result)
        if event_ids is not None:
            if not event_ids:
                return []
            placeholders = ",".join("?" for _ in event_ids)
            clauses.append(f"q.event_id IN ({placeholders})")
            params.extend(event_ids)
        where = " AND ".join(clauses)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT q.*, e.text, e.predicted_intent, e.predicted_domain, "
                "e.model_version, e.schema_version, e.timestamp AS event_timestamp "
                "FROM review_queue q JOIN prediction_events e ON e.id = q.event_id "
                f"WHERE {where} ORDER BY q.reviewed_at ASC, q.id ASC",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def list_reviews(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT q.*, e.text, e.predicted_intent FROM review_queue q "
                "JOIN prediction_events e ON e.id = q.event_id ORDER BY q.created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def pending_review_page(
        self, *, limit: int = 25, offset: int = 0, search: str = "",
    ) -> dict[str, Any]:
        """Page the entire pending queue, oldest first, with literal substring search."""
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Review limit must be 1-100 and offset must be nonnegative")
        where = "q.status = 'PENDING'"
        parameters: tuple = ()
        if search:
            escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where += " AND (e.text LIKE ? ESCAPE '\\' OR e.predicted_intent LIKE ? ESCAPE '\\')"
            parameters = (f"%{escaped}%", f"%{escaped}%")
        joined = "FROM review_queue q JOIN prediction_events e ON e.id = q.event_id"
        with self._connect() as connection:
            # Counts and items describe one read snapshot, even during concurrent review.
            connection.execute("BEGIN")
            pending_total = connection.execute(
                "SELECT COUNT(*) FROM review_queue WHERE status = 'PENDING'"
            ).fetchone()[0]
            total = connection.execute(
                f"SELECT COUNT(*) {joined} WHERE {where}", parameters,
            ).fetchone()[0]
            rows = connection.execute(
                f"SELECT q.*, e.text, e.predicted_intent, e.model_version, e.schema_version "
                f"{joined} WHERE {where} ORDER BY q.created_at, q.id LIMIT ? OFFSET ?",
                (*parameters, limit, offset),
            ).fetchall()
        return {"items": [dict(row) for row in rows], "total": total,
                "pending_total": pending_total, "offset": offset, "limit": limit}

    def enqueue_review_selection(
        self,
        selection: ReviewSelection,
        *,
        reason: str,
        created_at: str,
    ) -> int:
        """Persist discovery/audit sampling while keeping one queue row per event."""
        queued = 0
        with self._connect() as connection:
            for item in selection.selected:
                event_id = item.candidate.sample_id
                event = connection.execute(
                    "SELECT model_version FROM prediction_events WHERE id = ?",
                    (event_id,),
                ).fetchone()
                if event is None:
                    raise ValueError(f"review selection references unknown event: {event_id}")
                if event["model_version"] != item.candidate.model_version:
                    raise ValueError("review selection model version mismatch")
                existing = connection.execute(
                    "SELECT id, status FROM review_queue WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                if existing is None:
                    connection.execute(
                        """
                        INSERT INTO review_queue (
                            id, event_id, reason, status, created_at,
                            selection_stratum, inclusion_probability
                        ) VALUES (?, ?, ?, 'PENDING', ?, ?, ?)
                        """,
                        (
                            str(uuid4()),
                            event_id,
                            reason,
                            created_at,
                            item.stratum,
                            item.inclusion_probability,
                        ),
                    )
                    queued += 1
                elif existing["status"] == "PENDING" and item.inclusion_probability:
                    # Random audit takes precedence because it supports unbiased metrics.
                    connection.execute(
                        """
                        UPDATE review_queue
                        SET selection_stratum = ?, inclusion_probability = ?
                        WHERE id = ?
                        """,
                        (item.stratum, item.inclusion_probability, existing["id"]),
                    )
                connection.execute(
                    "UPDATE prediction_events SET review_status = 'QUEUED' WHERE id = ?",
                    (event_id,),
                )
        return queued

    def complete_review(
        self,
        event_id: str,
        human_label: str,
        reviewed_at: str,
        *,
        review_result: str | None = None,
        reviewed_by: str | None = None,
    ) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE review_queue
                SET human_label = ?, resolved_label = ?, review_result = ?,
                    status = 'REVIEWED', reviewed_at = ?
                WHERE event_id = ? AND status = 'PENDING'
                """,
                (human_label, human_label, review_result, reviewed_at, event_id),
            )
            if cursor.rowcount == 0:
                return False
            connection.execute(
                "UPDATE prediction_events SET review_status = 'REVIEWED' WHERE id = ?",
                (event_id,),
            )
            for table in ("assistant_activity_feedback", "support_label_feedback"):
                if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                    connection.execute(f"UPDATE {table} SET status='REVIEWED' WHERE event_id=? AND review_id IN (SELECT id FROM review_queue WHERE event_id=? AND status='REVIEWED')",
                                       (event_id, event_id))
            if reviewed_by is not None:
                connection.execute("CREATE TABLE IF NOT EXISTS review_decision_audit (event_id TEXT NOT NULL, reviewer_id TEXT NOT NULL, label TEXT NOT NULL, result TEXT, reviewed_at TEXT NOT NULL)")
                connection.execute("INSERT INTO review_decision_audit VALUES (?, ?, ?, ?, ?)",
                                   (event_id, reviewed_by, human_label, review_result, reviewed_at))
        return True

    def list_structured_review_records(self, limit: int = 10_000) -> list[dict[str, Any]]:
        """Return only reviewed rows that declare old/OOS/new ground truth."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    q.event_id AS sample_id,
                    q.selection_stratum AS stratum,
                    q.review_result AS result,
                    e.model_version AS source_model_version,
                    e.predicted_intent AS predicted_label,
                    q.resolved_label,
                    q.inclusion_probability
                FROM review_queue q
                JOIN prediction_events e ON e.id = q.event_id
                WHERE q.status = 'REVIEWED' AND q.review_result IS NOT NULL
                ORDER BY q.reviewed_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_monitoring_window(self, metrics: MonitoringMetrics) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO drift_windows (
                    window_id, start_time, end_time, sample_count, ood_rate,
                    mean_confidence, predicted_intent_distribution_json,
                    covariate_drift_score, change_point, performance_drop, trigger_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metrics.window_id,
                    metrics.start_time,
                    metrics.end_time,
                    metrics.sample_count,
                    metrics.ood_rate,
                    metrics.mean_confidence,
                    json.dumps(metrics.predicted_intent_distribution, sort_keys=True),
                    metrics.covariate_drift_score,
                    int(metrics.change_point),
                    metrics.performance_drop,
                    metrics.trigger_status,
                ),
            )

    def list_monitoring_windows(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM drift_windows ORDER BY end_time DESC LIMIT ?", (limit,)
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            value = dict(row)
            value["predicted_intent_distribution"] = json.loads(
                value.pop("predicted_intent_distribution_json")
            )
            value["change_point"] = bool(value["change_point"])
            result.append(value)
        return result

    def list_retrain_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM retrain_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def create_retrain_job(self, record: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO retrain_jobs (
                    job_id, trigger_reason, dataset_version, schema_version,
                    model_parent, strategy, status, created_at, updated_at,
                    retrain_decision_id, retrain_evidence_sha256,
                    retrain_policy_sha256, retrain_payload_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["job_id"],
                    record["trigger_reason"],
                    record["dataset_version"],
                    record["schema_version"],
                    record["model_parent"],
                    record["strategy"],
                    record["status"],
                    record["created_at"],
                    record["updated_at"],
                    record.get("retrain_decision_id"),
                    record.get("retrain_evidence_sha256"),
                    record.get("retrain_policy_sha256"),
                    record.get("retrain_payload_sha256"),
                ),
            )

    def get_retrain_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM retrain_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def has_active_retrain_job(self) -> bool:
        with self._connect() as connection:
            count = connection.execute(
                """
                SELECT COUNT(*) FROM retrain_jobs
                WHERE status IN ('RETRAIN_QUEUED', 'TRAINING', 'EVALUATING')
                """
            ).fetchone()[0]
        return bool(count)

    def latest_failed_retrain_payload_sha256(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT retrain_payload_sha256 FROM retrain_jobs
                WHERE status IN ('FAILED', 'REJECTED')
                  AND retrain_payload_sha256 IS NOT NULL
                ORDER BY updated_at DESC
                LIMIT 1
                """
            ).fetchone()
        return str(row[0]) if row is not None else None

    def update_retrain_job(
        self, job_id: str, status: str, updated_at: str, error: str | None = None
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE retrain_jobs
                SET status = ?, updated_at = ?, error_message = ?
                WHERE job_id = ?
                """,
                (status, updated_at, error, job_id),
            )

    def upsert_model_version(self, model: RegisteredModel, created_at: str) -> None:
        metadata = model.metadata
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO model_versions (
                    model_version, run_id, artifact_uri, dataset_version,
                    schema_version, parent_version, macro_f1, old_f1,
                    new_f1, ood_auroc, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model.version,
                    model.run_id,
                    model.artifact_uri,
                    metadata.get("data_version"),
                    metadata.get("schema_version"),
                    metadata.get("parent_model"),
                    model.metrics.macro_f1,
                    model.metrics.old_intent_f1,
                    model.metrics.new_intent_f1,
                    model.metrics.ood_auroc,
                    model.status,
                    created_at,
                ),
            )

    def archive_other_model_versions(self, champion_version: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE model_versions SET status = 'archived' WHERE model_version <> ?",
                (champion_version,),
            )

    def list_model_versions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM model_versions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict[str, int]:
        tables = (
            "prediction_events",
            "review_queue",
            "drift_windows",
            "retrain_jobs",
            "model_versions",
        )
        with self._connect() as connection:
            return {
                table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in tables
            }
