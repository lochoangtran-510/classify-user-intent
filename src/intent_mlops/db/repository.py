from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

from intent_mlops.domain import (
    MonitoringMetrics,
    PredictionEvent,
    PredictionResult,
    RegisteredModel,
)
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

    def _connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(SCHEMA_SQL)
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

    def save_prediction(self, event: PredictionEvent) -> None:
        with self._connect() as connection:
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
            connection.execute(
                """
                INSERT INTO review_queue (
                    id, event_id, reason, status, created_at,
                    selection_stratum, inclusion_probability
                ) VALUES (?, ?, ?, 'PENDING', ?, ?, ?)
                """,
                (
                    review_id,
                    event_id,
                    reason,
                    created_at,
                    selection_stratum,
                    inclusion_probability,
                ),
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

    def list_reviews(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT q.*, e.text, e.predicted_intent FROM review_queue q "
                "JOIN prediction_events e ON e.id = q.event_id ORDER BY q.created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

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
