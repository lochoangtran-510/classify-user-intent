"""Low-cardinality SQLite and inference latency observation helpers."""
from __future__ import annotations

import logging
import sqlite3
import threading
from collections import defaultdict
from time import perf_counter

SCHEMA = """
CREATE TABLE IF NOT EXISTS inference_observations (
 outcome TEXT NOT NULL, bucket_ms INTEGER NOT NULL, count INTEGER NOT NULL,
 total_ms REAL NOT NULL, PRIMARY KEY(outcome, bucket_ms));
"""
BUCKETS = (10, 50, 100, 500, 1000, 5000, 30000, 120000)


class DBMetrics:
    """Process-local SQL execute timings; excludes row fetching."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.values = defaultdict(lambda: {"count": 0, "errors": 0, "busy": 0, "total_ms": 0.0})

    def observe(self, operation: str, elapsed: float, error: Exception | None) -> None:
        with self.lock:
            row = self.values[operation]
            row["count"] += 1
            row["total_ms"] += elapsed
            row["errors"] += int(error is not None)
            row["busy"] += int(
                getattr(error, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
            )

    def report(self) -> dict:
        with self.lock:
            return {
                "scope": "process_since_start",
                "sql_execute": [{"operation": k, **v} for k, v in sorted(self.values.items())],
            }


class ObservedConnection(sqlite3.Connection):
    observer: DBMetrics | None = None

    def _observed(self, method, operation: str, *args, **kwargs):
        start, error = perf_counter(), None
        try:
            return method(*args, **kwargs)
        except sqlite3.Error as exc:
            error = exc
            raise
        finally:
            if self.observer is not None:
                self.observer.observe(operation, (perf_counter() - start) * 1000, error)

    def execute(self, sql, *args, **kwargs):
        verb = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else "OTHER"
        operation = verb if verb in {"SELECT", "INSERT", "UPDATE", "DELETE", "BEGIN", "PRAGMA"} else "OTHER"
        return self._observed(super().execute, operation, sql, *args, **kwargs)

    def executemany(self, *args, **kwargs):
        return self._observed(super().executemany, "BATCH", *args, **kwargs)

    def executescript(self, *args, **kwargs):
        return self._observed(super().executescript, "SCHEMA", *args, **kwargs)

    def __exit__(self, *args):
        return self._observed(
            super().__exit__, "ROLLBACK" if args[0] is not None else "COMMIT", *args
        )


def observe_inference(repository, outcome: str, milliseconds: float) -> None:
    bucket = next((b for b in BUCKETS if milliseconds <= b), -1)
    try:
        with repository._connect() as conn:
            conn.execute(
                """INSERT INTO inference_observations VALUES (?, ?, 1, ?)
                ON CONFLICT(outcome,bucket_ms) DO UPDATE SET
                    count=count+1,
                    total_ms=total_ms+excluded.total_ms""",
                (outcome, bucket, milliseconds),
            )
    except sqlite3.Error:
        logging.getLogger(__name__).warning("Inference observation could not be persisted")
