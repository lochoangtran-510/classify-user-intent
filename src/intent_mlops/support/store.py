from __future__ import annotations

import hashlib
import json
import secrets
from contextlib import contextmanager
from datetime import UTC, datetime
from time import time
from uuid import uuid4

from intent_mlops.assistant.access import list_policy, scope, ticket_allowed
from intent_mlops.idempotency import IdempotencyConflict, PredictionInProgress
from intent_mlops.retraining.lineage import event_lineage
from intent_mlops.support.routing import FLOWS, INTENT_TO_FLOW

SCHEMA = """
CREATE TABLE IF NOT EXISTS support_users (
 id TEXT PRIMARY KEY, display_name TEXT NOT NULL, role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS support_sessions (
 token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES support_users(id),
 csrf_token TEXT NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS support_cards (
 id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES support_users(id),
 nickname TEXT NOT NULL, last4 TEXT NOT NULL, network TEXT NOT NULL, status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS support_transactions (
 id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES support_users(id),
 card_id TEXT NOT NULL REFERENCES support_cards(id), merchant TEXT NOT NULL,
 amount INTEGER NOT NULL, currency TEXT NOT NULL, status TEXT NOT NULL, occurred_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS support_requests (
 id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES support_users(id),
 idempotency_key TEXT NOT NULL, request_hash TEXT NOT NULL, text TEXT NOT NULL,
 event_id TEXT UNIQUE REFERENCES prediction_events(id), routing_json TEXT NOT NULL,
 prediction_json TEXT, created_at TEXT NOT NULL, UNIQUE(owner_id, idempotency_key));
CREATE TABLE IF NOT EXISTS support_tickets (
 id TEXT PRIMARY KEY, request_id TEXT UNIQUE NOT NULL REFERENCES support_requests(id),
 owner_id TEXT NOT NULL REFERENCES support_users(id), card_id TEXT REFERENCES support_cards(id),
 transaction_id TEXT REFERENCES support_transactions(id), flow TEXT NOT NULL, intent TEXT,
 department TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'OPEN', note TEXT NOT NULL,
 assignee_id TEXT REFERENCES support_users(id), version INTEGER NOT NULL DEFAULT 1,
 request_hash TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_support_tickets_owner ON support_tickets(owner_id, created_at);
CREATE TABLE IF NOT EXISTS support_ticket_receipts (
 owner_id TEXT NOT NULL REFERENCES support_users(id), idempotency_key TEXT NOT NULL,
 request_hash TEXT NOT NULL, response_json TEXT NOT NULL, PRIMARY KEY(owner_id, idempotency_key));
CREATE TABLE IF NOT EXISTS support_ticket_audit (
 id TEXT PRIMARY KEY, ticket_id TEXT NOT NULL REFERENCES support_tickets(id),
 actor_id TEXT NOT NULL REFERENCES support_users(id), action TEXT NOT NULL,
 before_json TEXT NOT NULL, after_json TEXT NOT NULL, note TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS support_label_feedback (
 id TEXT PRIMARY KEY, ticket_id TEXT NOT NULL REFERENCES support_tickets(id),
 event_id TEXT REFERENCES prediction_events(id), review_id TEXT REFERENCES review_queue(id),
 actor_id TEXT NOT NULL REFERENCES support_users(id), from_label TEXT, to_label TEXT NOT NULL,
 reason TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assistant_operation_receipts (
 actor_id TEXT NOT NULL, operation TEXT NOT NULL, idempotency_key TEXT NOT NULL,
 request_hash TEXT NOT NULL, response_json TEXT NOT NULL,
 PRIMARY KEY(actor_id, operation, idempotency_key));
CREATE TABLE IF NOT EXISTS assistant_intake_attempts (
 owner_id TEXT NOT NULL, idempotency_key TEXT NOT NULL, request_hash TEXT NOT NULL,
 created_at REAL NOT NULL, lease_until REAL NOT NULL, claim_id TEXT NOT NULL,
 PRIMARY KEY(owner_id, idempotency_key));
CREATE TABLE IF NOT EXISTS assistant_selections (
 request_id TEXT PRIMARY KEY REFERENCES support_requests(id), suggested_handler TEXT,
 selected_handler TEXT NOT NULL, source TEXT NOT NULL, catalog_version TEXT NOT NULL,
 actor_id TEXT NOT NULL REFERENCES support_users(id), created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assistant_request_traces (
 request_id TEXT PRIMARY KEY REFERENCES support_requests(id), correlation_id TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_intake_attempt_quota ON assistant_intake_attempts(owner_id, created_at);
"""

TRANSITIONS = {
    "OPEN": ["IN_PROGRESS"], "IN_PROGRESS": ["WAITING_CUSTOMER", "RESOLVED"],
    "WAITING_CUSTOMER": ["IN_PROGRESS", "RESOLVED"], "RESOLVED": ["CLOSED"], "CLOSED": [],
}


def now():
    return datetime.now(UTC).isoformat()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class SupportError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status = status
        self.code = code


class SupportStore:
    def __init__(self, repository):
        self.repository = repository
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def connect(self, *, write=False):
        connection = self.repository._connect()
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield connection
        finally:
            connection.close()

    def seed_demo(self):
        with self.connect(write=True) as c:
            c.executemany("INSERT OR IGNORE INTO support_users VALUES (?, ?, ?)", [
                ("customer-linh", "Trần Khánh Linh", "CUSTOMER"),
                ("customer-minh", "Nguyễn Hoàng Minh", "CUSTOMER"),
                ("agent-mai", "Mai Anh", "AGENT"), ("agent-nam", "Hải Nam", "AGENT"),
                ("operator-demo", "Vận hành demo", "OPERATOR"),
            ])
            c.executemany("INSERT OR IGNORE INTO support_cards VALUES (?, ?, ?, ?, ?, ?)", [
                ("card-linh-1", "customer-linh", "Luma Everyday", "4821", "VISA", "ACTIVE"),
                ("card-linh-2", "customer-linh", "Luma Travel", "9036", "MASTERCARD", "ACTIVE"),
                ("card-minh-1", "customer-minh", "Luma Everyday", "2408", "VISA", "ACTIVE"),
            ])
            c.executemany("INSERT OR IGNORE INTO support_transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
                ("txn-linh-1", "customer-linh", "card-linh-1", "Mây Coffee", 85000, "VND", "DECLINED", "2026-10-23T09:15:00+07:00"),
                ("txn-linh-2", "customer-linh", "card-linh-1", "Luma Mart", 245000, "VND", "COMPLETED", "2026-10-22T18:30:00+07:00"),
                ("txn-linh-3", "customer-linh", "card-linh-2", "Demo Hotel", 1250000, "VND", "DECLINED", "2026-10-23T14:00:00+07:00"),
                ("txn-minh-1", "customer-minh", "card-minh-1", "Demo Market", 120000, "VND", "DECLINED", "2026-10-23T11:00:00+07:00"),
            ])

    def profiles(self):
        with self.connect() as c:
            return [dict(row) for row in c.execute("SELECT * FROM support_users ORDER BY role DESC, id")]

    def login(self, user_id):
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
        with self.connect(write=True) as c:
            user = c.execute("SELECT * FROM support_users WHERE id = ?", (user_id,)).fetchone()
            if user is None:
                raise SupportError(401, "Tài khoản demo không hợp lệ")
            c.execute("INSERT INTO support_sessions VALUES (?, ?, ?, ?)",
                      (hashlib.sha256(token.encode()).hexdigest(), user_id, csrf, time() + 8 * 3600))
        return {"user": dict(user), "access_token": token, "csrf_token": csrf}

    def session(self, token):
        digest = hashlib.sha256(token.encode()).hexdigest()
        with self.connect() as c:
            row = c.execute("SELECT u.*, s.csrf_token FROM support_sessions s "
                            "JOIN support_users u ON u.id = s.user_id "
                            "WHERE s.token_hash = ? AND s.expires_at > ?", (digest, time())).fetchone()
        if row is None:
            raise SupportError(401, "Vui lòng đăng nhập lại")
        return dict(row)

    def logout(self, token):
        with self.connect(write=True) as c:
            c.execute("DELETE FROM support_sessions WHERE token_hash = ?",
                      (hashlib.sha256(token.encode()).hexdigest(),))

    @staticmethod
    def intake_digest(text, selected_flow=None):
        # Preserve existing text-only receipts while binding manual retries to their choice.
        return fingerprint(text if selected_flow is None else {"text": text, "selected_flow": selected_flow})

    def claim_intake(self, user_id, key, text, *, per_minute=20, concurrent=2, lease_seconds=180, selected_flow=None):
        timestamp, digest, claim = time(), self.intake_digest(text, selected_flow), uuid4().hex
        with self.connect(write=True) as c:
            existing = c.execute("SELECT * FROM assistant_intake_attempts WHERE owner_id=? AND idempotency_key=?", (user_id, key)).fetchone()
            if existing:
                if existing["request_hash"] != digest:
                    raise IdempotencyConflict("Nội dung đã thay đổi")
                if existing["lease_until"] > timestamp:
                    raise PredictionInProgress()
            if concurrent is not None and c.execute("SELECT COUNT(*) FROM assistant_intake_attempts WHERE owner_id=? AND lease_until>?", (user_id, timestamp)).fetchone()[0] >= concurrent:
                raise SupportError(429, "Đang có nhiều yêu cầu xử lý. Vui lòng thử lại", "RATE_LIMITED")
            if not existing and c.execute("SELECT COUNT(*) FROM assistant_intake_attempts WHERE owner_id=? AND created_at>?", (user_id, timestamp - 60)).fetchone()[0] >= per_minute:
                raise SupportError(429, "Bạn đã đạt giới hạn yêu cầu trong phút này", "RATE_LIMITED")
            c.execute("INSERT INTO assistant_intake_attempts VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(owner_id,idempotency_key) DO UPDATE SET lease_until=excluded.lease_until, claim_id=excluded.claim_id",
                      (user_id, key, digest, timestamp, timestamp + lease_seconds, claim))
        return claim

    def release_intake(self, user_id, key, claim):
        with self.connect(write=True) as c:
            c.execute("UPDATE assistant_intake_attempts SET lease_until=0 WHERE owner_id=? AND idempotency_key=? AND claim_id=?", (user_id, key, claim))

    @staticmethod
    def operation_receipt(c, actor, operation, key, payload):
        row = c.execute("SELECT * FROM assistant_operation_receipts WHERE actor_id=? AND operation=? AND idempotency_key=?", (actor["id"], operation, key)).fetchone()
        if row:
            if row["request_hash"] != fingerprint(payload):
                raise IdempotencyConflict("Thông tin phản hồi đã thay đổi")
            return json.loads(row["response_json"])

    @staticmethod
    def save_operation_receipt(c, actor, operation, key, payload, result):
        c.execute("INSERT INTO assistant_operation_receipts VALUES (?, ?, ?, ?, ?)",
                  (actor["id"], operation, key, fingerprint(payload), json.dumps(result)))

    @staticmethod
    def selection(c, actor, request, handler, source=None):
        routing = json.loads(request["routing_json"])
        suggested = routing["flow"] if routing.get("kind") == "SUPPORTED" else None
        if source == "MODEL_SUGGESTION" and suggested != handler:
            raise SupportError(422, "Chức năng không khớp gợi ý ban đầu")
        source = source or ("MODEL_SUGGESTION" if suggested == handler else "USER_SELECTION")
        c.execute("INSERT INTO assistant_selections VALUES (?, ?, ?, ?, ?, ?, ?)",
                  (request["id"], suggested, handler, source, routing.get("version", "legacy-unversioned"), actor["id"], now()))

    def cards(self, user_id):
        with self.connect() as c:
            return [dict(row) for row in c.execute(
                "SELECT id, nickname, last4, network, status FROM support_cards WHERE owner_id = ? ORDER BY id",
                (user_id,))]

    def transactions(self, user_id):
        with self.connect() as c:
            return [dict(row) for row in c.execute(
                "SELECT id, card_id, merchant, amount, currency, status, occurred_at "
                "FROM support_transactions WHERE owner_id = ? ORDER BY occurred_at DESC", (user_id,))]

    @staticmethod
    def request_view(row):
        return {"id": row["id"], "text": row["text"], "routing": json.loads(row["routing_json"]),
                "created_at": row["created_at"]}

    def existing_request(self, user_id, key, text, *, selected_flow=None):
        with self.connect() as c:
            row = c.execute("SELECT * FROM support_requests WHERE owner_id = ? AND idempotency_key = ?",
                            (user_id, key)).fetchone()
        if row is not None and row["request_hash"] != self.intake_digest(text, selected_flow):
            raise IdempotencyConflict("Mã gửi lại đã được dùng với nội dung khác")
        return self.request_view(row) if row is not None else None

    def save_request(self, user_id, key, text, routing, event=None, correlation_id=None, *, selected_flow=None):
        from dataclasses import asdict

        with self.connect(write=True) as c:
            c.execute("""INSERT OR IGNORE INTO support_requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                      (uuid4().hex, user_id, key, self.intake_digest(text, selected_flow), text,
                       event.event_id if event else None, json.dumps(routing),
                       json.dumps(asdict(event)) if event else None, now()))
            row = c.execute("SELECT * FROM support_requests WHERE owner_id = ? AND idempotency_key = ?",
                            (user_id, key)).fetchone()
            if row["request_hash"] != self.intake_digest(text, selected_flow):
                raise IdempotencyConflict("Mã gửi lại đã được dùng với nội dung khác")
            if correlation_id:
                c.execute("INSERT OR IGNORE INTO assistant_request_traces VALUES (?, ?)", (row["id"], correlation_id))
            return self.request_view(row)

    def request(self, user_id, request_id):
        with self.connect() as c:
            row = c.execute("SELECT * FROM support_requests WHERE owner_id = ? AND id = ?",
                            (user_id, request_id)).fetchone()
            if row is None:
                raise SupportError(404, "Không tìm thấy yêu cầu")
            return self.request_view(row)

    @staticmethod
    def audit(c, ticket_id, actor_id, action, before, after, note=""):
        c.execute("INSERT INTO support_ticket_audit VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                  (uuid4().hex, ticket_id, actor_id, action, json.dumps(before), json.dumps(after), note, now()))

    def ticket(self, actor, ticket_id, *, connection=None):
        if connection is None:
            with self.connect() as c:
                return self.ticket(actor, ticket_id, connection=c)
        c = connection
        row = c.execute("""SELECT t.*, u.display_name AS customer_name, a.display_name AS assignee_name,
            r.text, r.event_id, r.prediction_json, r.routing_json, c.nickname, c.last4, c.network
            FROM support_tickets t JOIN support_users u ON u.id = t.owner_id
            JOIN support_requests r ON r.id = t.request_id
            LEFT JOIN support_users a ON a.id = t.assignee_id
            LEFT JOIN support_cards c ON c.id = t.card_id WHERE t.id = ?""", (ticket_id,)).fetchone()
        if row is None or not ticket_allowed(actor, row):
            raise SupportError(404, "Không tìm thấy hồ sơ hỗ trợ")
        result = {key: row[key] for key in (
            "id", "request_id", "flow", "department", "status", "note", "assignee_id", "assignee_name",
            "version", "created_at", "updated_at", "customer_name", "text", "card_id", "transaction_id",
        )}
        selection = c.execute("SELECT suggested_handler, selected_handler, source, catalog_version FROM assistant_selections WHERE request_id=?", (row["request_id"],)).fetchone()
        result["selection"] = dict(selection) if selection else None
        result["title"] = FLOWS[row["flow"]]["title"]
        result["card"] = {"nickname": row["nickname"], "last4": row["last4"], "network": row["network"]} if row["card_id"] else None
        history = c.execute("""SELECT a.*, u.display_name AS actor_name FROM support_ticket_audit a
            JOIN support_users u ON u.id = a.actor_id WHERE ticket_id = ? ORDER BY created_at, id""", (ticket_id,))
        result["history"] = [{"action": item["action"], "actor_name": item["actor_name"],
                              "note": item["note"], "created_at": item["created_at"],
                              "after": json.loads(item["after_json"])} for item in history
                             if actor["role"] == "AGENT" or item["action"] != "CLASSIFICATION_CORRECTED"]
        if actor["role"] == "AGENT":
            result.update(intent=row["intent"], owner_id=row["owner_id"],
                          prediction=json.loads(row["prediction_json"]) if row["prediction_json"] else None,
                          routing=json.loads(row["routing_json"]),
                          allowed_transitions=TRANSITIONS[row["status"]])
            result["feedback"] = [dict(item) for item in c.execute(
                "SELECT * FROM support_label_feedback WHERE ticket_id = ? ORDER BY created_at", (ticket_id,))]
            result["lineage"] = event_lineage(c, row["event_id"])
        return result

    def tickets(self, actor, status=None, *, limit=None, cursor=None, query=""):
        where, params = list_policy(actor, tickets=True)
        if status:
            where += " AND status = ?"
            params.append(status)
        with self.connect() as c:
            if limit is not None or cursor:
                from intent_mlops.assistant.pagination import page
                return page(c, "support_tickets", where, params,
                            lambda item: self.ticket(actor, item, connection=c), limit=limit or 50,
                            cursor=cursor, query=query, binding=actor)
            ids = [row[0] for row in c.execute(
                f"SELECT id FROM support_tickets WHERE {where} ORDER BY created_at DESC, id DESC LIMIT 100", params)]
            return [self.ticket(actor, ticket_id, connection=c) for ticket_id in ids]

    def feedback(self, c, ticket_id, actor, event_id, old, new, reason):
        review_id = None
        if event_id:
            pending = c.execute("SELECT id FROM review_queue WHERE event_id = ? AND status = 'PENDING' LIMIT 1",
                                (event_id,)).fetchone()
            review_id = pending[0] if pending else uuid4().hex
            if pending is None:
                self.repository._enqueue_review(c, review_id, event_id, "SUPPORT_FEEDBACK", now())
        proposal_id = uuid4().hex
        c.execute("INSERT INTO support_label_feedback VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                  (proposal_id, ticket_id, event_id, review_id, actor["id"], old, new,
                   reason, "PENDING_REVIEW" if review_id else "UNLINKED", now()))
        return {"id": proposal_id, "review_id": review_id, "status": "PENDING_REVIEW" if review_id else "UNLINKED"}

    def create_ticket(self, actor, key, payload):
        digest = fingerprint(payload)
        with self.connect(write=True) as c:
            receipt = c.execute("SELECT * FROM support_ticket_receipts WHERE owner_id = ? AND idempotency_key = ?",
                                (actor["id"], key)).fetchone()
            if receipt:
                if receipt["request_hash"] != digest:
                    raise IdempotencyConflict("Mã tạo ticket đã được dùng với thông tin khác")
                return json.loads(receipt["response_json"])
            request = c.execute("SELECT * FROM support_requests WHERE id = ? AND owner_id = ?",
                                (payload["request_id"], actor["id"])).fetchone()
            if request is None:
                raise SupportError(404, "Không tìm thấy yêu cầu")
            has_activities = c.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'assistant_activities'").fetchone()
            if has_activities and c.execute("SELECT 1 FROM assistant_activities WHERE request_id = ?", (request["id"],)).fetchone():
                raise SupportError(409, "Yêu cầu này đã được thực hiện thành hoạt động")
            if payload["flow"] != "manual" and not payload.get("card_id"):
                raise SupportError(422, "Vui lòng chọn thẻ cần hỗ trợ")
            if payload.get("card_id") and not c.execute(
                "SELECT 1 FROM support_cards WHERE id = ? AND owner_id = ?",
                (payload["card_id"], actor["id"]),
            ).fetchone():
                raise SupportError(404, "Không tìm thấy thẻ")
            if payload["flow"] == "declined_card" and not payload.get("transaction_id"):
                raise SupportError(422, "Vui lòng chọn giao dịch gặp vấn đề")
            if payload.get("transaction_id") and not c.execute(
                "SELECT 1 FROM support_transactions WHERE id = ? AND owner_id = ? AND card_id = ?",
                (payload["transaction_id"], actor["id"], payload.get("card_id")),
            ).fetchone():
                raise SupportError(404, "Không tìm thấy giao dịch của thẻ đã chọn")
            old = c.execute("SELECT id, request_hash FROM support_tickets WHERE request_id = ?", (request["id"],)).fetchone()
            if old:
                if old["request_hash"] != digest:
                    raise SupportError(409, "Yêu cầu này đã có ticket với thông tin khác")
                ticket_id = old["id"]
            else:
                ticket_id, timestamp = "HT-" + uuid4().hex[:12].upper(), now()
                flow = FLOWS[payload["flow"]]
                prediction = json.loads(request["prediction_json"]) if request["prediction_json"] else None
                predicted = prediction["prediction"]["predicted_intent"] if prediction else None
                c.execute("""INSERT INTO support_tickets (
                    id, request_id, owner_id, card_id, transaction_id, flow, intent, department,
                    note, request_hash, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                          (ticket_id, request["id"], actor["id"], payload.get("card_id"),
                           payload.get("transaction_id"), payload["flow"], flow["intent"] or predicted,
                           flow["department"], payload.get("note", ""), digest, timestamp, timestamp))
                self.audit(c, ticket_id, actor["id"], "CREATED", {}, {"status": "OPEN", "flow": payload["flow"]})
                self.selection(c, actor, request, payload["flow"], payload.get("selection_source"))
                suggested = json.loads(request["routing_json"])["flow"]
                if suggested != payload["flow"] and flow["intent"]:
                    self.feedback(c, ticket_id, actor, request["event_id"], predicted, flow["intent"],
                                  "Khách hàng chọn lại luồng hỗ trợ trước khi xác nhận")
            result = self.ticket(actor, ticket_id, connection=c)
            c.execute("INSERT INTO support_ticket_receipts VALUES (?, ?, ?, ?)",
                      (actor["id"], key, digest, json.dumps(result)))
            return result

    def change_ticket(self, actor, ticket_id, action, payload, key=None):
        if actor.get("role") != "AGENT" or not scope(actor, "tickets:write"):
            raise SupportError(403, "Không có quyền xử lý phiếu")
        operation = "classification:" + ticket_id
        key = key or fingerprint(payload)
        with self.connect(write=True) as c:
            ticket = self.ticket(actor, ticket_id, connection=c)
            if action == "classification":
                receipt = self.operation_receipt(c, actor, operation, key, payload)
                if receipt:
                    return receipt
            if ticket["version"] != payload["version"]:
                raise SupportError(409, "Hồ sơ vừa được cập nhật. Hãy làm mới trước khi lưu", "VERSION_CONFLICT")
            if action == "claim":
                if ticket["assignee_id"] not in (None, actor["id"]):
                    raise SupportError(409, "Hồ sơ đã được nhân viên khác nhận xử lý")
                if ticket["status"] == "CLOSED":
                    raise SupportError(409, "Hồ sơ đã đóng")
                if ticket["assignee_id"] == actor["id"]:
                    return ticket
                c.execute("UPDATE support_tickets SET assignee_id = ?, version = version + 1, updated_at = ? WHERE id = ?",
                          (actor["id"], now(), ticket_id))
                self.audit(c, ticket_id, actor["id"], "CLAIMED", {}, {"assignee_id": actor["id"]})
            else:
                if ticket["assignee_id"] != actor["id"]:
                    raise SupportError(403, "Chỉ nhân viên phụ trách được cập nhật hồ sơ này")
                if action == "status":
                    if payload["status"] not in ticket["allowed_transitions"]:
                        raise SupportError(409, "Chuyển trạng thái không hợp lệ", "INVALID_TRANSITION")
                    c.execute("UPDATE support_tickets SET status = ?, version = version + 1, updated_at = ? WHERE id = ?",
                              (payload["status"], now(), ticket_id))
                    self.audit(c, ticket_id, actor["id"], "STATUS_UPDATED", {"status": ticket["status"]},
                               {"status": payload["status"]}, payload["note"])
                elif action == "classification":
                    if ticket["status"] == "CLOSED":
                        raise SupportError(409, "Hồ sơ đã đóng")
                    intent = payload["intent"]
                    flow_id = INTENT_TO_FLOW.get(intent, "manual")
                    c.execute("UPDATE support_tickets SET intent = ?, flow = ?, department = ?, "
                              "version = version + 1, updated_at = ? WHERE id = ?",
                              (intent, flow_id, FLOWS[flow_id]["department"], now(), ticket_id))
                    event_id = c.execute("SELECT event_id FROM support_requests WHERE id = ?",
                                         (ticket["request_id"],)).fetchone()[0]
                    proposal = self.feedback(c, ticket_id, actor, event_id, ticket["intent"], intent, payload["reason"])
                    self.audit(c, ticket_id, actor["id"], "CLASSIFICATION_CORRECTED",
                               {"intent": ticket["intent"], "flow": ticket["flow"]},
                               {"intent": intent, "flow": flow_id}, payload["reason"])
            result = self.ticket(actor, ticket_id, connection=c)
            if action == "classification":
                result["proposal"] = proposal
                self.save_operation_receipt(c, actor, operation, key, payload, result)
            return result
