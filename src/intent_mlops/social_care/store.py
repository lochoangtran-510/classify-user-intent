from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOCIAL_CARE_DB = PROJECT_ROOT / "runtime" / "social_care" / "demo.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS posts (
    post_id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    category TEXT NOT NULL,
    title_vi TEXT NOT NULL,
    title_en TEXT NOT NULL,
    price_label TEXT NOT NULL,
    badge TEXT NOT NULL,
    summary_vi TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS comments (
    comment_id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(post_id),
    author_name TEXT NOT NULL,
    source_channel TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'public_comment',
    privacy_redirected INTEGER NOT NULL DEFAULT 0,
    training_consent INTEGER NOT NULL DEFAULT 1,
    pii_redacted INTEGER NOT NULL DEFAULT 0,
    rich_cards_json TEXT NOT NULL DEFAULT '[]',
    source_sample_id TEXT,
    original_text TEXT NOT NULL,
    detected_lang TEXT NOT NULL,
    normalized_en_text TEXT NOT NULL,
    translation_provider TEXT NOT NULL,
    model_version TEXT NOT NULL,
    inference_source TEXT NOT NULL,
    predicted_intent TEXT NOT NULL,
    predicted_domain TEXT NOT NULL,
    ood_score REAL NOT NULL,
    ood_threshold REAL NOT NULL,
    is_ood INTEGER NOT NULL,
    action_type TEXT NOT NULL,
    reply_text TEXT,
    staff_reply_text TEXT,
    staff_replied_by TEXT,
    staff_replied_at TEXT,
    ticket_id TEXT,
    latency_ms REAL NOT NULL,
    cold_start INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bookings (
    booking_id TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    price TEXT DEFAULT '',
    meta TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'CONFIRMED',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    comment_id TEXT NOT NULL REFERENCES comments(comment_id),
    department TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    predicted_intent TEXT NOT NULL,
    summary TEXT NOT NULL,
    assigned_note TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_items (
    review_id TEXT PRIMARY KEY,
    comment_id TEXT UNIQUE NOT NULL REFERENCES comments(comment_id),
    cluster_id TEXT,
    normalized_en_text TEXT NOT NULL,
    original_text TEXT NOT NULL,
    ood_score REAL NOT NULL,
    review_status TEXT NOT NULL,
    confirmed_label TEXT,
    reviewer_note TEXT DEFAULT '',
    reviewed_by TEXT,
    reviewed_by_email TEXT,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS monitoring_windows (
    window_id TEXT PRIMARY KEY,
    window_index INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    ood_count INTEGER NOT NULL,
    ood_rate REAL NOT NULL,
    auto_reply_rate REAL NOT NULL,
    drift_alert INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mlops_cycles (
    cycle_id TEXT PRIMARY KEY,
    cycle_mode TEXT NOT NULL,
    scenario TEXT NOT NULL,
    snapshot_sha256 TEXT NOT NULL,
    new_intents_json TEXT NOT NULL,
    new_sample_count INTEGER NOT NULL,
    replay_sample_count INTEGER NOT NULL,
    gates_json TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    candidate_version TEXT NOT NULL,
    mlflow_run_id TEXT,
    mlflow_model_version TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS active_serving_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    active_alias TEXT NOT NULL,
    model_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    intent_count INTEGER NOT NULL,
    ood_threshold REAL NOT NULL,
    extra_learned_intents_json TEXT NOT NULL,
    inference_mode TEXT NOT NULL,
    auto_scheduler_enabled INTEGER NOT NULL DEFAULT 0,
    mlflow_champion_version TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS translation_cache (
    source_hash TEXT PRIMARY KEY,
    source_lang TEXT NOT NULL,
    source_text TEXT NOT NULL,
    translated_en TEXT NOT NULL,
    provider TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mlops_notifications (
    notification_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    champion_changed INTEGER NOT NULL DEFAULT 0,
    previous_champion TEXT,
    current_champion TEXT,
    candidate_version TEXT,
    mlflow_model_version TEXT,
    mlflow_run_id TEXT,
    mlflow_run_url TEXT,
    failed_gates TEXT,
    new_intents_json TEXT NOT NULL DEFAULT '[]',
    new_sample_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class SocialCareStore:
    """SQLite WAL store for Luma Travel & Dining Social Care Demo."""

    def __init__(self, db_path: Path = DEFAULT_SOCIAL_CARE_DB) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(comments)").fetchall()
            }
            if "channel" not in existing_cols:
                conn.execute(
                    "ALTER TABLE comments ADD COLUMN channel TEXT NOT NULL DEFAULT 'public_comment'"
                )
            if "privacy_redirected" not in existing_cols:
                conn.execute(
                    "ALTER TABLE comments ADD COLUMN privacy_redirected INTEGER NOT NULL DEFAULT 0"
                )
            if "training_consent" not in existing_cols:
                conn.execute(
                    "ALTER TABLE comments ADD COLUMN training_consent INTEGER NOT NULL DEFAULT 1"
                )
            if "pii_redacted" not in existing_cols:
                conn.execute(
                    "ALTER TABLE comments ADD COLUMN pii_redacted INTEGER NOT NULL DEFAULT 0"
                )
            if "rich_cards_json" not in existing_cols:
                conn.execute(
                    "ALTER TABLE comments ADD COLUMN rich_cards_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "staff_reply_text" not in existing_cols:
                conn.execute("ALTER TABLE comments ADD COLUMN staff_reply_text TEXT")
            if "staff_replied_by" not in existing_cols:
                conn.execute("ALTER TABLE comments ADD COLUMN staff_replied_by TEXT")
            if "staff_replied_at" not in existing_cols:
                conn.execute("ALTER TABLE comments ADD COLUMN staff_replied_at TEXT")
            review_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(review_items)").fetchall()
            }
            if "reviewed_by" not in review_cols:
                conn.execute("ALTER TABLE review_items ADD COLUMN reviewed_by TEXT")
            if "reviewed_by_email" not in review_cols:
                conn.execute("ALTER TABLE review_items ADD COLUMN reviewed_by_email TEXT")

    def reset_demo_data(self) -> None:
        with self._connect() as conn:
            for table in (
                "review_items",
                "tickets",
                "comments",
                "bookings",
                "posts",
                "monitoring_windows",
                "mlops_cycles",
                "mlops_notifications",
                "active_serving_state",
                "translation_cache",
            ):
                conn.execute(f"DELETE FROM {table}")

    # ------------------------------------------------------------------
    # Posts & Comments
    # ------------------------------------------------------------------
    def upsert_post(self, post: dict[str, Any]) -> None:
        now = post.get("created_at") or utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO posts (
                    post_id, slug, category, title_vi, title_en,
                    price_label, badge, summary_vi, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(post_id) DO UPDATE SET
                    slug = excluded.slug,
                    category = excluded.category,
                    title_vi = excluded.title_vi,
                    title_en = excluded.title_en,
                    price_label = excluded.price_label,
                    badge = excluded.badge,
                    summary_vi = excluded.summary_vi
                """,
                (
                    post["post_id"],
                    post["slug"],
                    post["category"],
                    post["title_vi"],
                    post["title_en"],
                    post["price_label"],
                    post["badge"],
                    post["summary_vi"],
                    now,
                ),
            )

    def list_posts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM posts ORDER BY rowid ASC").fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _hydrate_comment(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        raw_cards = item.get("rich_cards_json")
        try:
            item["rich_cards"] = json.loads(raw_cards) if isinstance(raw_cards, str) and raw_cards else []
        except ValueError:
            item["rich_cards"] = []
        return item

    def list_posts_with_comments(
        self,
        limit_per_post: int = 50,
        *,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        posts = self.list_posts()
        with self._connect() as conn:
            for post in posts:
                if channel == "public_comment":
                    rows = conn.execute(
                        """
                        SELECT * FROM comments
                        WHERE post_id = ? AND (channel = 'public_comment' OR privacy_redirected = 1)
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT ?
                        """,
                        (post["post_id"], limit_per_post),
                    ).fetchall()
                elif channel is not None:
                    rows = conn.execute(
                        """
                        SELECT * FROM comments
                        WHERE post_id = ? AND channel = ?
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT ?
                        """,
                        (post["post_id"], channel, limit_per_post),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM comments
                        WHERE post_id = ?
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT ?
                        """,
                        (post["post_id"], limit_per_post),
                    ).fetchall()
                post["comments"] = [self._hydrate_comment(r) for r in rows]
                count_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM comments WHERE post_id = ?",
                    (post["post_id"],),
                ).fetchone()
                pub_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM comments
                    WHERE post_id = ? AND (channel = 'public_comment' OR privacy_redirected = 1)
                    """,
                    (post["post_id"],),
                ).fetchone()
                dm_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM comments WHERE post_id = ? AND channel = 'private_dm'",
                    (post["post_id"],),
                ).fetchone()
                post["comment_count"] = int(count_row["cnt"]) if count_row else 0
                post["public_comment_count"] = int(pub_row["cnt"]) if pub_row else 0
                post["private_dm_count"] = int(dm_row["cnt"]) if dm_row else 0
        return posts

    def insert_comment(self, comment: dict[str, Any]) -> dict[str, Any]:
        created_at = comment.get("created_at") or utc_now_iso()
        raw_cards = comment.get("rich_cards")
        cards_json = (
            comment["rich_cards_json"]
            if "rich_cards_json" in comment
            else json.dumps(raw_cards if isinstance(raw_cards, list) else [], ensure_ascii=False)
        )
        record = {
            "comment_id": comment["comment_id"],
            "post_id": comment["post_id"],
            "author_name": comment["author_name"],
            "source_channel": comment["source_channel"],
            "channel": comment.get("channel") or "public_comment",
            "privacy_redirected": int(comment.get("privacy_redirected", 0)),
            "training_consent": int(comment.get("training_consent", 1)),
            "pii_redacted": int(comment.get("pii_redacted", 0)),
            "rich_cards_json": cards_json,
            "source_sample_id": comment.get("source_sample_id"),
            "original_text": comment["original_text"],
            "detected_lang": comment["detected_lang"],
            "normalized_en_text": comment["normalized_en_text"],
            "translation_provider": comment["translation_provider"],
            "model_version": comment["model_version"],
            "inference_source": comment["inference_source"],
            "predicted_intent": comment["predicted_intent"],
            "predicted_domain": comment["predicted_domain"],
            "ood_score": float(comment["ood_score"]),
            "ood_threshold": float(comment["ood_threshold"]),
            "is_ood": int(comment["is_ood"]),
            "action_type": comment["action_type"],
            "reply_text": comment.get("reply_text"),
            "ticket_id": comment.get("ticket_id"),
            "latency_ms": float(comment["latency_ms"]),
            "cold_start": int(comment.get("cold_start", 0)),
            "created_at": created_at,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO comments (
                    comment_id, post_id, author_name, source_channel, channel, privacy_redirected,
                    training_consent, pii_redacted, rich_cards_json,
                    source_sample_id, original_text, detected_lang, normalized_en_text,
                    translation_provider, model_version, inference_source, predicted_intent,
                    predicted_domain, ood_score, ood_threshold, is_ood, action_type, reply_text,
                    ticket_id, latency_ms, cold_start, created_at
                ) VALUES (
                    :comment_id, :post_id, :author_name, :source_channel, :channel, :privacy_redirected,
                    :training_consent, :pii_redacted, :rich_cards_json,
                    :source_sample_id, :original_text, :detected_lang, :normalized_en_text,
                    :translation_provider, :model_version, :inference_source, :predicted_intent,
                    :predicted_domain, :ood_score, :ood_threshold, :is_ood, :action_type, :reply_text,
                    :ticket_id, :latency_ms, :cold_start, :created_at
                )
                """,
                record,
            )
        record["rich_cards"] = json.loads(cards_json)
        return record

    def list_comments(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM comments ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._hydrate_comment(r) for r in rows]

    def list_messages(
        self,
        *,
        channel: str | None = None,
        author_name: str | None = None,
        post_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if channel:
            clauses.append("c.channel = ?")
            params.append(channel)
        if author_name:
            clauses.append("LOWER(c.author_name) = LOWER(?)")
            params.append(author_name.strip())
        if post_id:
            clauses.append("c.post_id = ?")
            params.append(post_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT c.*, p.title_vi AS post_title_vi, p.badge AS post_badge
                FROM comments c
                LEFT JOIN posts p ON p.post_id = c.post_id
                {where_sql}
                ORDER BY c.created_at DESC, c.rowid DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._hydrate_comment(r) for r in rows]

    def count_comments(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM comments").fetchone()
            return int(row["cnt"]) if row else 0

    def save_staff_reply(
        self,
        comment_id: str,
        *,
        reply_text: str,
        staff_name: str = "Chuyên viên CSKH",
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE comments
                SET staff_reply_text = ?, staff_replied_by = ?, staff_replied_at = ?
                WHERE comment_id = ?
                """,
                (reply_text.strip(), staff_name.strip() or "Chuyên viên CSKH", now, comment_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT c.*, p.title_vi AS post_title_vi, p.badge AS post_badge
                FROM comments c
                LEFT JOIN posts p ON p.post_id = c.post_id
                WHERE c.comment_id = ?
                """,
                (comment_id,),
            ).fetchone()
            return self._hydrate_comment(row) if row else None

    # ------------------------------------------------------------------
    # Customer Bookings (Persisted from Rich Card actions)
    # ------------------------------------------------------------------
    def next_booking_id(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM bookings").fetchone()
            seq = (int(row["cnt"]) if row else 0) + 1
            return f"BK-{seq:04d}"

    def insert_booking(self, booking: dict[str, Any]) -> dict[str, Any]:
        now = booking.get("created_at") or utc_now_iso()
        record = {
            "booking_id": booking.get("booking_id") or self.next_booking_id(),
            "customer_name": booking["customer_name"],
            "kind": booking["kind"],
            "title": booking["title"],
            "price": booking.get("price", ""),
            "meta": booking.get("meta", ""),
            "status": booking.get("status", "CONFIRMED"),
            "created_at": now,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bookings (
                    booking_id, customer_name, kind, title, price, meta, status, created_at
                ) VALUES (
                    :booking_id, :customer_name, :kind, :title, :price, :meta, :status, :created_at
                )
                """,
                record,
            )
        return record

    def list_bookings(
        self, *, customer_name: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if customer_name:
                rows = conn.execute(
                    """
                    SELECT * FROM bookings
                    WHERE LOWER(customer_name) = LOWER(?)
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (customer_name.strip(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM bookings ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Tickets
    # ------------------------------------------------------------------
    def next_ticket_id(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM tickets").fetchone()
            seq = (int(row["cnt"]) if row else 0) + 1
            return f"TK-{seq:04d}"

    def insert_ticket(self, ticket: dict[str, Any]) -> dict[str, Any]:
        now = ticket.get("created_at") or utc_now_iso()
        record = {
            "ticket_id": ticket["ticket_id"],
            "comment_id": ticket["comment_id"],
            "department": ticket["department"],
            "priority": ticket["priority"],
            "status": ticket.get("status", "OPEN"),
            "predicted_intent": ticket["predicted_intent"],
            "summary": ticket["summary"],
            "assigned_note": ticket.get("assigned_note", ""),
            "created_at": now,
            "updated_at": ticket.get("updated_at") or now,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tickets (
                    ticket_id, comment_id, department, priority, status,
                    predicted_intent, summary, assigned_note, created_at, updated_at
                ) VALUES (
                    :ticket_id, :comment_id, :department, :priority, :status,
                    :predicted_intent, :summary, :assigned_note, :created_at, :updated_at
                )
                """,
                record,
            )
        return record

    def list_tickets(
        self,
        *,
        department: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if department:
            clauses.append("t.department = ?")
            params.append(department)
        if status:
            clauses.append("t.status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT t.*, c.original_text, c.normalized_en_text, c.detected_lang, c.author_name, c.post_id
            FROM tickets t
            JOIN comments c ON c.comment_id = t.comment_id
            {where_sql}
            ORDER BY t.created_at DESC, t.rowid DESC
        """
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def update_ticket_status(
        self,
        ticket_id: str,
        *,
        status: str,
        assigned_note: str | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._connect() as conn:
            if assigned_note is not None:
                cur = conn.execute(
                    """
                    UPDATE tickets
                    SET status = ?, assigned_note = ?, updated_at = ?
                    WHERE ticket_id = ?
                    """,
                    (status, assigned_note, now, ticket_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE tickets SET status = ?, updated_at = ? WHERE ticket_id = ?",
                    (status, now, ticket_id),
                )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
            return dict(row) if row else None

    # ------------------------------------------------------------------
    # OOD Review Items
    # ------------------------------------------------------------------
    def insert_review_item(self, item: dict[str, Any]) -> dict[str, Any]:
        record = {
            "review_id": item["review_id"],
            "comment_id": item["comment_id"],
            "cluster_id": item.get("cluster_id"),
            "normalized_en_text": item["normalized_en_text"],
            "original_text": item["original_text"],
            "ood_score": float(item["ood_score"]),
            "review_status": item.get("review_status", "PENDING"),
            "confirmed_label": item.get("confirmed_label"),
            "reviewer_note": item.get("reviewer_note", ""),
            "reviewed_by": item.get("reviewed_by"),
            "reviewed_by_email": item.get("reviewed_by_email"),
            "reviewed_at": item.get("reviewed_at"),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO review_items (
                    review_id, comment_id, cluster_id, normalized_en_text, original_text,
                    ood_score, review_status, confirmed_label, reviewer_note,
                    reviewed_by, reviewed_by_email, reviewed_at
                ) VALUES (
                    :review_id, :comment_id, :cluster_id, :normalized_en_text, :original_text,
                    :ood_score, :review_status, :confirmed_label, :reviewer_note,
                    :reviewed_by, :reviewed_by_email, :reviewed_at
                )
                """,
                record,
            )
        return record

    def list_review_items(self, *, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM review_items WHERE review_status = ? ORDER BY rowid DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_items ORDER BY rowid DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def update_review_cluster_assignments(self, mapping: dict[str, str]) -> None:
        if not mapping:
            return
        with self._connect() as conn:
            conn.executemany(
                "UPDATE review_items SET cluster_id = ? WHERE review_id = ?",
                [(cluster_id, review_id) for review_id, cluster_id in mapping.items()],
            )

    def confirm_review_items(
        self,
        *,
        review_ids: list[str] | None = None,
        cluster_id: str | None = None,
        confirmed_label: str,
        review_status: str = "CONFIRMED",
        reviewer_note: str = "",
        reviewed_by: str = "",
        reviewed_by_email: str = "",
    ) -> int:
        is_reset = review_status == "PENDING"
        now = None if is_reset else utc_now_iso()
        stored_label = None if is_reset else confirmed_label
        stored_reviewer = None if is_reset else (reviewed_by.strip() or "Chuyên viên CSKH")
        stored_email = None if is_reset else (reviewed_by_email.strip() or None)
        with self._connect() as conn:
            if review_ids:
                placeholders = ",".join("?" for _ in review_ids)
                cur = conn.execute(
                    f"""
                    UPDATE review_items
                    SET review_status = ?, confirmed_label = ?, reviewer_note = ?,
                        reviewed_by = ?, reviewed_by_email = ?, reviewed_at = ?
                    WHERE review_id IN ({placeholders})
                    """,
                    [
                        review_status,
                        stored_label,
                        reviewer_note,
                        stored_reviewer,
                        stored_email,
                        now,
                        *review_ids,
                    ],
                )
                return int(cur.rowcount)
            if cluster_id:
                cur = conn.execute(
                    """
                    UPDATE review_items
                    SET review_status = ?, confirmed_label = ?, reviewer_note = ?,
                        reviewed_by = ?, reviewed_by_email = ?, reviewed_at = ?
                    WHERE cluster_id = ?
                    """,
                    (
                        review_status,
                        stored_label,
                        reviewer_note,
                        stored_reviewer,
                        stored_email,
                        now,
                        cluster_id,
                    ),
                )
                return int(cur.rowcount)
        return 0

    def get_confirmed_intent_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT confirmed_label, COUNT(*) AS cnt
                FROM review_items
                WHERE review_status = 'CONFIRMED' AND confirmed_label IS NOT NULL AND confirmed_label != ''
                GROUP BY confirmed_label
                ORDER BY cnt DESC
                """
            ).fetchall()
            return {str(r["confirmed_label"]): int(r["cnt"]) for r in rows}

    def get_confirmed_review_texts(self) -> dict[str, list[str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT confirmed_label, normalized_en_text, original_text
                FROM review_items
                WHERE review_status = 'CONFIRMED' AND confirmed_label IS NOT NULL AND confirmed_label != ''
                ORDER BY rowid ASC
                """
            ).fetchall()
        grouped: dict[str, list[str]] = {}
        for row in rows:
            lbl = str(row["confirmed_label"]).strip()
            txt = str(row["normalized_en_text"] or row["original_text"] or "").strip()
            if lbl and txt:
                grouped.setdefault(lbl, []).append(txt)
        return grouped

    # ------------------------------------------------------------------
    # Monitoring Windows & MLOps Cycles
    # ------------------------------------------------------------------
    def upsert_monitoring_window(self, window: dict[str, Any]) -> None:
        created_at = window.get("created_at") or utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO monitoring_windows (
                    window_id, window_index, sample_count, ood_count,
                    ood_rate, auto_reply_rate, drift_alert, model_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(window_id) DO UPDATE SET
                    window_index = excluded.window_index,
                    sample_count = excluded.sample_count,
                    ood_count = excluded.ood_count,
                    ood_rate = excluded.ood_rate,
                    auto_reply_rate = excluded.auto_reply_rate,
                    drift_alert = excluded.drift_alert,
                    model_version = excluded.model_version
                """,
                (
                    window["window_id"],
                    int(window["window_index"]),
                    int(window["sample_count"]),
                    int(window["ood_count"]),
                    float(window["ood_rate"]),
                    float(window["auto_reply_rate"]),
                    int(window["drift_alert"]),
                    window["model_version"],
                    created_at,
                ),
            )

    def list_monitoring_windows(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM monitoring_windows ORDER BY window_index ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_mlops_cycle(self, cycle: dict[str, Any]) -> dict[str, Any]:
        created_at = cycle.get("created_at") or utc_now_iso()
        record = {
            "cycle_id": cycle["cycle_id"],
            "cycle_mode": cycle["cycle_mode"],
            "scenario": cycle["scenario"],
            "snapshot_sha256": cycle["snapshot_sha256"],
            "new_intents_json": (
                cycle["new_intents_json"]
                if isinstance(cycle["new_intents_json"], str)
                else json.dumps(cycle["new_intents_json"])
            ),
            "new_sample_count": int(cycle["new_sample_count"]),
            "replay_sample_count": int(cycle["replay_sample_count"]),
            "gates_json": (
                cycle["gates_json"]
                if isinstance(cycle["gates_json"], str)
                else json.dumps(cycle["gates_json"])
            ),
            "accepted": int(cycle["accepted"]),
            "candidate_version": cycle["candidate_version"],
            "mlflow_run_id": cycle.get("mlflow_run_id"),
            "mlflow_model_version": cycle.get("mlflow_model_version"),
            "created_at": created_at,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mlops_cycles (
                    cycle_id, cycle_mode, scenario, snapshot_sha256,
                    new_intents_json, new_sample_count, replay_sample_count,
                    gates_json, accepted, candidate_version,
                    mlflow_run_id, mlflow_model_version, created_at
                ) VALUES (
                    :cycle_id, :cycle_mode, :scenario, :snapshot_sha256,
                    :new_intents_json, :new_sample_count, :replay_sample_count,
                    :gates_json, :accepted, :candidate_version,
                    :mlflow_run_id, :mlflow_model_version, :created_at
                )
                """,
                record,
            )
        return record

    def list_mlops_cycles(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM mlops_cycles ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["new_intents"] = json.loads(item["new_intents_json"])
                item["gates"] = json.loads(item["gates_json"])
                out.append(item)
            return out

    # ------------------------------------------------------------------
    # MLOps Retrain & Champion Change Notifications
    # ------------------------------------------------------------------
    def insert_mlops_notification(self, notif: dict[str, Any]) -> dict[str, Any]:
        created_at = notif.get("created_at") or utc_now_iso()
        raw_intents = notif.get("new_intents")
        intents_json = (
            notif["new_intents_json"]
            if isinstance(notif.get("new_intents_json"), str)
            else json.dumps(list(raw_intents or []), ensure_ascii=False)
        )
        record = {
            "notification_id": notif["notification_id"],
            "event_type": notif["event_type"],
            "severity": notif.get("severity", "info"),
            "title": notif["title"],
            "message": notif["message"],
            "champion_changed": int(bool(notif.get("champion_changed", False))),
            "previous_champion": notif.get("previous_champion"),
            "current_champion": notif.get("current_champion"),
            "candidate_version": notif.get("candidate_version"),
            "mlflow_model_version": notif.get("mlflow_model_version"),
            "mlflow_run_id": notif.get("mlflow_run_id"),
            "mlflow_run_url": notif.get("mlflow_run_url"),
            "failed_gates": notif.get("failed_gates"),
            "new_intents_json": intents_json,
            "new_sample_count": int(notif.get("new_sample_count", 0)),
            "created_at": created_at,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mlops_notifications (
                    notification_id, event_type, severity, title, message,
                    champion_changed, previous_champion, current_champion,
                    candidate_version, mlflow_model_version, mlflow_run_id,
                    mlflow_run_url, failed_gates, new_intents_json,
                    new_sample_count, created_at
                ) VALUES (
                    :notification_id, :event_type, :severity, :title, :message,
                    :champion_changed, :previous_champion, :current_champion,
                    :candidate_version, :mlflow_model_version, :mlflow_run_id,
                    :mlflow_run_url, :failed_gates, :new_intents_json,
                    :new_sample_count, :created_at
                )
                """,
                record,
            )
        record["champion_changed"] = bool(record["champion_changed"])
        record["new_intents"] = json.loads(intents_json)
        return record

    def list_mlops_notifications(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM mlops_notifications ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["champion_changed"] = bool(item["champion_changed"])
                try:
                    item["new_intents"] = json.loads(item.get("new_intents_json") or "[]")
                except ValueError:
                    item["new_intents"] = []
                out.append(item)
            return out

    def get_latest_champion_notification(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM mlops_notifications
                WHERE event_type IN ('CHAMPION_PROMOTED', 'CHAMPION_UNCHANGED', 'CHAMPION_ROLLBACK')
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            item = dict(row)
            item["champion_changed"] = bool(item["champion_changed"])
            try:
                item["new_intents"] = json.loads(item.get("new_intents_json") or "[]")
            except ValueError:
                item["new_intents"] = []
            return item

    # ------------------------------------------------------------------
    # Active Serving State (Atomic Pointer)
    # ------------------------------------------------------------------
    def get_serving_state(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM active_serving_state WHERE id = 1").fetchone()
            if row is None:
                return None
            state = dict(row)
            state["extra_learned_intents"] = json.loads(state["extra_learned_intents_json"])
            return state

    def save_serving_state(self, state: dict[str, Any]) -> dict[str, Any]:
        updated_at = state.get("updated_at") or utc_now_iso()
        extras = state.get("extra_learned_intents", [])
        extras_json = (
            state["extra_learned_intents_json"]
            if "extra_learned_intents_json" in state
            else json.dumps(list(extras))
        )
        record = {
            "active_alias": state["active_alias"],
            "model_version": state["model_version"],
            "schema_version": state["schema_version"],
            "intent_count": int(state["intent_count"]),
            "ood_threshold": float(state["ood_threshold"]),
            "extra_learned_intents_json": extras_json,
            "inference_mode": state["inference_mode"],
            "auto_scheduler_enabled": int(state.get("auto_scheduler_enabled", 0)),
            "mlflow_champion_version": state.get("mlflow_champion_version"),
            "updated_at": updated_at,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO active_serving_state (
                    id, active_alias, model_version, schema_version,
                    intent_count, ood_threshold, extra_learned_intents_json,
                    inference_mode, auto_scheduler_enabled, mlflow_champion_version, updated_at
                ) VALUES (
                    1, :active_alias, :model_version, :schema_version,
                    :intent_count, :ood_threshold, :extra_learned_intents_json,
                    :inference_mode, :auto_scheduler_enabled, :mlflow_champion_version, :updated_at
                )
                ON CONFLICT(id) DO UPDATE SET
                    active_alias = excluded.active_alias,
                    model_version = excluded.model_version,
                    schema_version = excluded.schema_version,
                    intent_count = excluded.intent_count,
                    ood_threshold = excluded.ood_threshold,
                    extra_learned_intents_json = excluded.extra_learned_intents_json,
                    inference_mode = excluded.inference_mode,
                    auto_scheduler_enabled = excluded.auto_scheduler_enabled,
                    mlflow_champion_version = excluded.mlflow_champion_version,
                    updated_at = excluded.updated_at
                """,
                record,
            )
        return self.get_serving_state() or record

    # ------------------------------------------------------------------
    # Translation Cache
    # ------------------------------------------------------------------
    def get_cached_translation(self, source_hash: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM translation_cache WHERE source_hash = ?",
                (source_hash,),
            ).fetchone()
            return dict(row) if row else None

    def put_cached_translation(
        self,
        *,
        source_hash: str,
        source_lang: str,
        source_text: str,
        translated_en: str,
        provider: str,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO translation_cache (
                    source_hash, source_lang, source_text, translated_en, provider, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_hash) DO UPDATE SET
                    translated_en = excluded.translated_en,
                    provider = excluded.provider,
                    created_at = excluded.created_at
                """,
                (source_hash, source_lang, source_text, translated_en, provider, now),
            )

    # ------------------------------------------------------------------
    # Analytics Summary
    # ------------------------------------------------------------------
    def get_analytics_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            comments = [
                dict(r)
                for r in conn.execute(
                    "SELECT predicted_intent, action_type, is_ood, detected_lang, channel, privacy_redirected FROM comments"
                ).fetchall()
            ]
            open_tickets_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM tickets WHERE status != 'RESOLVED'"
            ).fetchone()
            urgent_tickets_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM tickets WHERE status != 'RESOLVED' AND priority IN ('URGENT', 'HIGH')"
            ).fetchone()
            pending_reviews_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM review_items WHERE review_status = 'PENDING'"
            ).fetchone()
            confirmed_reviews_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM review_items WHERE review_status = 'CONFIRMED'"
            ).fetchone()

        total = len(comments)
        action_counts = Counter(c["action_type"] for c in comments)
        intent_counts = Counter(
            c["predicted_intent"] for c in comments if c["predicted_intent"] != "oos"
        )
        lang_counts = Counter(c["detected_lang"] for c in comments)
        channel_counts = Counter(c.get("channel") or "public_comment" for c in comments)
        privacy_redirected_count = sum(int(c.get("privacy_redirected") or 0) for c in comments)
        windows = self.list_monitoring_windows()
        latest_window = windows[-1] if windows else None

        auto_reply_count = action_counts.get("AUTO_REPLY", 0)
        urgent_ticket_count = action_counts.get("URGENT_TICKET", 0)
        ood_block_count = action_counts.get("OOD_BLOCK", 0)

        return {
            "total_comments": total,
            "auto_reply_count": auto_reply_count,
            "urgent_ticket_count": urgent_ticket_count,
            "ood_block_count": ood_block_count,
            "auto_resolution_rate": round(auto_reply_count / total, 4) if total else 0.0,
            "open_tickets": int(open_tickets_row["cnt"]) if open_tickets_row else 0,
            "open_urgent_tickets": int(urgent_tickets_row["cnt"]) if urgent_tickets_row else 0,
            "pending_ood_reviews": int(pending_reviews_row["cnt"]) if pending_reviews_row else 0,
            "confirmed_ood_reviews": int(confirmed_reviews_row["cnt"]) if confirmed_reviews_row else 0,
            "current_window_ood_rate": float(latest_window["ood_rate"]) if latest_window else 0.0,
            "drift_alert": bool(latest_window["drift_alert"]) if latest_window else False,
            "top_intents": [
                {"intent": intent, "count": count}
                for intent, count in intent_counts.most_common(10)
            ],
            "action_breakdown": {
                "AUTO_REPLY": auto_reply_count,
                "URGENT_TICKET": urgent_ticket_count,
                "OOD_BLOCK": ood_block_count,
            },
            "language_breakdown": dict(lang_counts),
            "channel_breakdown": {
                "public_comment": channel_counts.get("public_comment", 0),
                "private_dm": channel_counts.get("private_dm", 0),
            },
            "privacy_redirected_count": privacy_redirected_count,
            "windows": windows,
        }

    def get_observability_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT inference_source, action_type, channel, latency_ms, cold_start, is_ood, source_channel
                FROM comments
                """
            ).fetchall()
            open_tickets = int(
                conn.execute("SELECT COUNT(*) AS cnt FROM tickets WHERE status != 'RESOLVED'").fetchone()["cnt"]
            )
            bookings_count = int(conn.execute("SELECT COUNT(*) AS cnt FROM bookings").fetchone()["cnt"])
            cycles_count = int(conn.execute("SELECT COUNT(*) AS cnt FROM mlops_cycles").fetchone()["cnt"])

        total = len(rows)
        live_rows = [r for r in rows if r["source_channel"] == "web_live"]
        source_counts = Counter(str(r["inference_source"]) for r in rows)
        live_source_counts = Counter(str(r["inference_source"]) for r in live_rows)
        action_counts = Counter(str(r["action_type"]) for r in rows)
        cold_starts = sum(int(r["cold_start"] or 0) for r in rows)

        def _percentiles(values: list[float]) -> dict[str, float]:
            if not values:
                return {"p50_ms": 0.0, "p95_ms": 0.0, "avg_ms": 0.0}
            ordered = sorted(values)
            n = len(ordered)
            p50 = ordered[min(n - 1, round(0.50 * (n - 1)))]
            p95 = ordered[min(n - 1, round(0.95 * (n - 1)))]
            avg = sum(ordered) / n
            return {
                "p50_ms": round(float(p50), 2),
                "p95_ms": round(float(p95), 2),
                "avg_ms": round(float(avg), 2),
            }

        all_lat = [float(r["latency_ms"] or 0.0) for r in rows]
        gpu_lat = [float(r["latency_ms"] or 0.0) for r in rows if r["inference_source"] == "live_modal_gpu"]
        fb_lat = [
            float(r["latency_ms"] or 0.0)
            for r in rows
            if r["inference_source"] != "live_modal_gpu"
        ]
        live_gpu_cnt = source_counts.get("live_modal_gpu", 0)
        fallback_cnt = total - live_gpu_cnt
        live_web_total = len(live_rows)
        live_web_gpu = live_source_counts.get("live_modal_gpu", 0)
        live_web_fallback = live_web_total - live_web_gpu
        windows = self.list_monitoring_windows()
        latest_window = windows[-1] if windows else None

        return {
            "total_requests": total,
            "live_web_requests": live_web_total,
            "inference_source_counts": dict(source_counts),
            "live_modal_gpu_count": live_gpu_cnt,
            "local_fallback_count": fallback_cnt,
            "fallback_rate": round(fallback_cnt / total, 4) if total else 0.0,
            "live_web_fallback_rate": round(live_web_fallback / live_web_total, 4) if live_web_total else 0.0,
            "cold_start_count": cold_starts,
            "latency_all": _percentiles(all_lat),
            "latency_modal_gpu": _percentiles(gpu_lat),
            "latency_local_fallback": _percentiles(fb_lat),
            "action_counts": dict(action_counts),
            "open_tickets": open_tickets,
            "bookings_count": bookings_count,
            "live_cycles_count": cycles_count,
            "current_window_ood_rate": float(latest_window["ood_rate"]) if latest_window else 0.0,
            "drift_alert": bool(latest_window["drift_alert"]) if latest_window else False,
        }
