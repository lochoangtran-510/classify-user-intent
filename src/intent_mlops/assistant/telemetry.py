"""Low-cardinality observations and durable business/review aggregates. No raw text or IDs."""
from __future__ import annotations

import logging
import sqlite3
import threading
from collections import defaultdict
from datetime import UTC, datetime
from time import perf_counter

SCHEMA = """
CREATE TABLE IF NOT EXISTS inference_observations (
 outcome TEXT NOT NULL, bucket_ms INTEGER NOT NULL, count INTEGER NOT NULL,
 total_ms REAL NOT NULL, PRIMARY KEY(outcome, bucket_ms));
"""
BUCKETS = (10, 50, 100, 500, 1000, 5000, 30000, 120000)


class DBMetrics:
    """Process-local SQL execute timings; excludes row fetching and is not a DB-wide exporter."""
    def __init__(self):
        self.lock = threading.Lock()
        self.values = defaultdict(lambda: {"count": 0, "errors": 0, "busy": 0, "total_ms": 0.0})

    def observe(self, operation, elapsed, error):
        with self.lock:
            row = self.values[operation]
            row["count"] += 1
            row["total_ms"] += elapsed
            row["errors"] += int(error is not None)
            row["busy"] += int(getattr(error, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED))

    def report(self):
        with self.lock:
            return {"scope": "process_since_start", "sql_execute": [{"operation": k, **v} for k, v in sorted(self.values.items())]}


class ObservedConnection(sqlite3.Connection):
    observer = None

    def _observed(self, method, operation, *args, **kwargs):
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
        return self._observed(super().__exit__, "ROLLBACK" if args[0] is not None else "COMMIT", *args)


def observe_inference(repository, outcome, milliseconds):
    bucket = next((b for b in BUCKETS if milliseconds <= b), -1)
    try:
        with repository._connect() as c:
            c.execute("""INSERT INTO inference_observations VALUES (?, ?, 1, ?)
                ON CONFLICT(outcome,bucket_ms) DO UPDATE SET count=count+1,total_ms=total_ms+excluded.total_ms""",
                      (outcome, bucket, milliseconds))
    except sqlite3.Error:
        # Telemetry failure must neither repeat inference nor hide its actual error.
        logging.getLogger(__name__).warning("Inference observation could not be persisted")


def distribution(values):
    values = sorted(values)
    return {"samples": len(values), "p50": values[int((len(values)-1)*.5)] if values else None,
            "p95": values[int((len(values)-1)*.95)] if values else None}


def seconds(start, end):
    return max(0.0, (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())


def operational_report(repository):
    import json

    from intent_mlops.assistant.catalog import CAPABILITIES, DOMAINS
    from intent_mlops.retraining.lineage import membership_summary

    now = datetime.now(UTC).isoformat()
    domains = {key: {"domain": key, "requests": 0, "completed": 0, "pending": 0,
                     "selected": 0, "reselected": 0, "needs_staff": 0, "cancelled": 0, "handled_seconds": [], "ticket_age": []}
               for key in (*DOMAINS, "unassigned")}
    with repository._connect() as c:
        c.execute("BEGIN")  # Numerators and denominators come from one read snapshot.
        inference = [dict(r) for r in c.execute("SELECT * FROM inference_observations ORDER BY outcome,bucket_ms")]
        predictions = [dict(r) for r in c.execute("""SELECT model_version,schema_version,
            CASE cold_start WHEN 1 THEN 'cold' WHEN 0 THEN 'warm' ELSE 'unknown' END AS thermal_state,
            COUNT(*) AS count,AVG(latency_ms) AS mean_gateway_ms,AVG(server_latency_ms) AS mean_server_ms,
            SUM(is_ood) AS ood FROM prediction_events GROUP BY 1,2,3""")]
        routing_counts = [dict(r) for r in c.execute("SELECT json_extract(routing_json,'$.kind') AS kind,COUNT(*) AS count FROM support_requests GROUP BY 1")]
        proposal_report = []
        for table, label in (("assistant_activity_feedback", "proposed_intent"), ("support_label_feedback", "to_label")):
            proposal_report.append(dict(c.execute(f"""SELECT COUNT(*) AS proposals,
                SUM(CASE WHEN q.status='REVIEWED' THEN 1 ELSE 0 END) AS reviewed,
                SUM(CASE WHEN q.status='REVIEWED' AND f.{label} != COALESCE(q.resolved_label,q.human_label) THEN 1 ELSE 0 END) AS disagreement
                FROM {table} f LEFT JOIN review_queue q ON q.id=f.review_id""").fetchone()))
        reviews = list(c.execute("SELECT status,created_at,reviewed_at FROM review_queue"))
        membership = membership_summary(c)
        for row in c.execute("""SELECT r.created_at,r.routing_json,s.selected_handler,s.suggested_handler,
            a.status AS activity_status,a.kind,a.created_at AS activity_created,t.status AS ticket_status,
            (SELECT MIN(h.created_at) FROM support_ticket_audit h WHERE h.ticket_id=t.id
             AND h.action='STATUS_UPDATED' AND json_extract(h.after_json,'$.status')='RESOLVED') AS resolved_at
            FROM support_requests r LEFT JOIN assistant_selections s ON s.request_id=r.id
            LEFT JOIN assistant_activities a ON a.request_id=r.id
            LEFT JOIN support_tickets t ON t.request_id=r.id"""):
            routing = json.loads(row["routing_json"])
            selected = row["selected_handler"]
            domain = (CAPABILITIES[row["kind"]][0] if row["kind"] in CAPABILITIES else
                      "credit_cards" if selected in {"lost_card", "damaged_card", "declined_card"} else routing.get("domain"))
            d = domains.get(domain, domains["unassigned"])
            d["requests"] += 1
            d["selected"] += int(selected is not None)
            d["reselected"] += int(selected is not None and selected != row["suggested_handler"])
            d["needs_staff"] += int(row["ticket_status"] is not None or routing.get("kind") in {"UNAVAILABLE", "UNSUPPORTED", "REJECTED"})
            complete = row["activity_status"] in {"DONE", "ACTIVE", "CONFIRMED"} or row["ticket_status"] in {"RESOLVED", "CLOSED"}
            d["completed"] += int(complete)
            d["cancelled"] += int(row["activity_status"] == "CANCELLED")
            if row["ticket_status"] in {"OPEN", "IN_PROGRESS", "WAITING_CUSTOMER"}:
                d["ticket_age"].append(seconds(row["created_at"], now))
            d["pending"] += int(row["activity_status"] == "PENDING" or row["ticket_status"] in {"OPEN", "IN_PROGRESS", "WAITING_CUSTOMER"})
            end = row["resolved_at"] if row["ticket_status"] else row["activity_created"]
            if complete and end:
                d["handled_seconds"].append(seconds(row["created_at"], end))
        review_report = {"pending": sum(r["status"] == "PENDING" for r in reviews),
                         "reviewed": sum(r["status"] == "REVIEWED" for r in reviews),
                         "reviewed_last_24h": sum(r["reviewed_at"] is not None and seconds(r["reviewed_at"], now) <= 86400 for r in reviews),
                         "pending_age_seconds": distribution([seconds(r["created_at"], now) for r in reviews if r["status"] == "PENDING"]),
                         "turnaround_seconds": distribution([seconds(r["created_at"], r["reviewed_at"]) for r in reviews if r["reviewed_at"]]),
                         "proposals": proposal_report, "membership": membership}
    for d in domains.values():
        d["completion_rate"] = d["completed"] / d["requests"] if d["requests"] else None
        d["reselection_rate"] = d["reselected"] / d["selected"] if d["selected"] else None
        d["staff_rate"] = d["needs_staff"] / d["requests"] if d["requests"] else None
        d["handling_seconds"] = distribution(d.pop("handled_seconds"))
        ages = d.pop("ticket_age")
        d["pending_ticket_age_seconds"] = {**distribution(ages), "oldest": max(ages) if ages else None}
    db = repository.db_metrics.report()
    db["file_bytes"] = repository.database_path.stat().st_size
    wal = repository.database_path.with_name(repository.database_path.name + "-wal")
    db["wal_bytes"] = wal.stat().st_size if wal.exists() else 0
    return {"observed_at": now, "scope": "database_lifetime", "inference": {"histogram": inference, "persisted_predictions": predictions,
            "queue_time": {"status": "not_measured", "reason": "intake rejects excess concurrency instead of maintaining an inference queue"},
            "bucket_semantics": "exclusive buckets; -1 means above 120000ms; completed calls only; cache hits excluded"},
            "database": db, "routing": routing_counts, "business": list(domains.values()), "review": review_report,
            "definitions": {"completion_rate": "DONE/ACTIVE/CONFIRMED activities or RESOLVED/CLOSED tickets divided by intakes; excludes cancelled and pending leave requests",
                "reselection_rate": "selected handler differs from suggestion, divided by intakes with a committed selection",
                "staff_rate": "ticket created or routing requires staff, divided by intakes",
                "handling_seconds": "intake to activity creation or first ticket resolution for completed requests; includes user waiting time",
                "domain": "executed activity domain, else selected card flow domain, else routing domain; unknown is unassigned",
                "coverage": "inference from instrumentation installation; business/review from persisted records; no text/user/request IDs"}}
