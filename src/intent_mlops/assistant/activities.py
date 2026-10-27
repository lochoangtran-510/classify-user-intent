from __future__ import annotations

import ast
import json
import operator
from datetime import date, datetime, timedelta
from uuid import uuid4
from zoneinfo import ZoneInfo

from intent_mlops.assistant import distance
from intent_mlops.assistant.access import activity_allowed, list_policy, scope
from intent_mlops.assistant.catalog import CAPABILITIES, WRITE_ACTIONS
from intent_mlops.idempotency import IdempotencyConflict
from intent_mlops.retraining.lineage import event_lineage
from intent_mlops.support.store import SupportError, fingerprint, now

ZONE = ZoneInfo("Asia/Ho_Chi_Minh")
SCHEMA = """
CREATE TABLE IF NOT EXISTS assistant_accounts (
 id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES support_users(id),
 title TEXT NOT NULL, amount INTEGER NOT NULL, currency TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assistant_meetings (
 id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES support_users(id),
 title TEXT NOT NULL, starts_at TEXT NOT NULL, location TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assistant_restaurants (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, cuisine TEXT NOT NULL, area TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assistant_flights (
 number TEXT PRIMARY KEY, origin TEXT NOT NULL, destination TEXT NOT NULL,
 departure TEXT NOT NULL, status TEXT NOT NULL, gate TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assistant_activities (
 id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES support_users(id),
 request_id TEXT UNIQUE NOT NULL REFERENCES support_requests(id), kind TEXT NOT NULL,
 status TEXT NOT NULL, parameters_json TEXT NOT NULL, result_json TEXT NOT NULL,
 version INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_assistant_activities_owner ON assistant_activities(owner_id, created_at);
CREATE TABLE IF NOT EXISTS assistant_activity_receipts (
 owner_id TEXT NOT NULL REFERENCES support_users(id), idempotency_key TEXT NOT NULL,
 request_hash TEXT NOT NULL, response_json TEXT NOT NULL, PRIMARY KEY(owner_id, idempotency_key));
CREATE TABLE IF NOT EXISTS assistant_activity_audit (
 id TEXT PRIMARY KEY, activity_id TEXT NOT NULL REFERENCES assistant_activities(id),
 actor_id TEXT NOT NULL REFERENCES support_users(id), action TEXT NOT NULL,
 note TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assistant_activity_feedback (
 id TEXT PRIMARY KEY, activity_id TEXT NOT NULL REFERENCES assistant_activities(id),
 actor_id TEXT NOT NULL REFERENCES support_users(id), event_id TEXT REFERENCES prediction_events(id),
 review_id TEXT REFERENCES review_queue(id), predicted_intent TEXT, proposed_intent TEXT NOT NULL,
 reason TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
"""


def calculate(expression):
    if not isinstance(expression, str) or not 1 <= len(expression) <= 100:
        raise SupportError(422, "Biểu thức tối đa 100 ký tự")
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                  ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in operations:
            result = operations[type(node.op)](value(node.left), value(node.right))
        elif isinstance(node, ast.UnaryOp) and type(node.op) in operations:
            result = operations[type(node.op)](value(node.operand))
        else:
            raise ValueError("unsupported")
        if not -1e15 < result < 1e15:
            raise ValueError("out of range")
        return result
    try:
        return value(ast.parse(expression, mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError) as exc:
        raise SupportError(422, "Chỉ hỗ trợ số, ngoặc và các phép + − × / trong giới hạn cho phép") from exc


def text(parameters, key, maximum=160):
    value = parameters.get(key)
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= maximum:
        raise SupportError(422, f"Trường {key} cần có nội dung, tối đa {maximum} ký tự")
    return value.strip()


class ActivityStore:
    def __init__(self, support):
        self.support = support
        with support.connect() as c:
            c.executescript(SCHEMA)

    def seed_demo(self):
        tomorrow = (datetime.now(ZONE) + timedelta(days=1)).date().isoformat()
        with self.support.connect(write=True) as c:
            c.executemany("INSERT OR IGNORE INTO assistant_accounts VALUES (?, ?, ?, ?, ?)", [
                ("account-linh", "customer-linh", "Tài khoản thanh toán demo · •••• 4821", 24850000, "VND"),
                ("account-minh", "customer-minh", "Tài khoản thanh toán demo · •••• 2408", 12700000, "VND"),
            ])
            c.executemany("INSERT OR IGNORE INTO assistant_meetings VALUES (?, ?, ?, ?, ?)", [
                ("meeting-linh-1", "customer-linh", "Đồng bộ dự án", tomorrow + "T09:00:00+07:00", "Phòng Mây · tầng 3"),
                ("meeting-linh-2", "customer-linh", "Gặp đối tác Hà Nội", tomorrow + "T15:30:00+07:00", "Văn phòng demo Hà Nội"),
                ("meeting-minh-1", "customer-minh", "Kế hoạch tuần", tomorrow + "T10:00:00+07:00", "Phòng Sen"),
            ])
            c.executemany("INSERT OR IGNORE INTO assistant_restaurants VALUES (?, ?, ?, ?)", [
                ("restaurant-moc", "Mộc Garden", "Ẩm thực Việt · vườn xanh", "Ba Đình, Hà Nội"),
                ("restaurant-haru", "Haru Table", "Ẩm thực Nhật · không gian yên tĩnh", "Hoàn Kiếm, Hà Nội"),
                ("restaurant-casa", "Casa Pasta", "Ẩm thực Ý · bếp mở", "Quận 1, TP.HCM"),
            ])
            c.executemany("INSERT OR IGNORE INTO assistant_flights VALUES (?, ?, ?, ?, ?, ?)", [
                ("LM218", "SGN", "HAN", tomorrow + "T11:00:00+07:00", "Đúng giờ · dữ liệu demo", "A08"),
                ("LM302", "HAN", "DAD", tomorrow + "T17:15:00+07:00", "Đúng giờ · dữ liệu demo", "B12"),
            ])

    def resources(self, actor):
        with self.support.connect() as c:
            return {"distance_locations": distance.locations(), "restaurants": [dict(row) for row in c.execute("SELECT * FROM assistant_restaurants ORDER BY id")],
                    "flights": [dict(row) for row in c.execute("SELECT * FROM assistant_flights ORDER BY number")],
                    "cards": self.support.cards(actor["id"]),
                    "transactions": self.support.transactions(actor["id"])}

    def view(self, actor, activity_id, *, connection=None):
        if connection is None:
            with self.support.connect() as c:
                return self.view(actor, activity_id, connection=c)
        c = connection
        row = c.execute("""SELECT a.*, r.text, r.event_id, r.prediction_json, r.routing_json, u.display_name
            FROM assistant_activities a JOIN support_requests r ON r.id = a.request_id
            JOIN support_users u ON u.id = a.owner_id WHERE a.id = ?""", (activity_id,)).fetchone()
        if row is None or not activity_allowed(actor, row):
            raise SupportError(404, "Không tìm thấy hoạt động")
        result = {key: row[key] for key in ("id", "request_id", "kind", "status", "version", "created_at", "updated_at", "text")}
        result.update(title=CAPABILITIES[row["kind"]][1], domain=CAPABILITIES[row["kind"]][0],
                      parameters=json.loads(row["parameters_json"]), result=json.loads(row["result_json"]),
                      cancellable=row["kind"] in WRITE_ACTIONS and row["status"] in {"ACTIVE", "CONFIRMED", "PENDING"})
        result["history"] = [dict(item) for item in c.execute(
            "SELECT action, note, created_at FROM assistant_activity_audit WHERE activity_id = ? ORDER BY created_at, id",
            (activity_id,))]
        selection = c.execute("SELECT suggested_handler, selected_handler, source, catalog_version FROM assistant_selections WHERE request_id=?", (row["request_id"],)).fetchone()
        result["selection"] = dict(selection) if selection else None
        if actor["role"] == "AGENT":
            result.update(owner_id=row["owner_id"], owner_name=row["display_name"],
                          prediction=json.loads(row["prediction_json"]) if row["prediction_json"] else None,
                          routing=json.loads(row["routing_json"]), feedback=[dict(item) for item in c.execute(
                              "SELECT * FROM assistant_activity_feedback WHERE activity_id = ? ORDER BY created_at", (activity_id,))])
            result["lineage"] = event_lineage(c, row["event_id"])
        return result

    def list(self, actor, *, limit=None, cursor=None, status=None, query=""):
        with self.support.connect() as c:
            where, params = list_policy(actor)
            if status:
                where += " AND status = ?"
                params.append(status)
            if limit is not None or cursor:
                from intent_mlops.assistant.pagination import page
                return page(c, "assistant_activities", where, params,
                            lambda item: self.view(actor, item, connection=c), limit=limit or 50,
                            cursor=cursor, query=query, binding=actor)
            ids = [row[0] for row in c.execute(
                f"SELECT id FROM assistant_activities WHERE {where} ORDER BY created_at DESC, id DESC LIMIT 100", params)]
            return [self.view(actor, item, connection=c) for item in ids]

    @staticmethod
    def audit(c, activity_id, actor, action, note=""):
        c.execute("INSERT INTO assistant_activity_audit VALUES (?, ?, ?, ?, ?, ?)",
                  (uuid4().hex, activity_id, actor["id"], action, note, now()))

    def feedback(self, c, actor, activity_id, intent, reason):
        row = c.execute("""SELECT r.event_id, r.prediction_json FROM assistant_activities a
            JOIN support_requests r ON r.id = a.request_id WHERE a.id = ?""", (activity_id,)).fetchone()
        event_id, review_id = row["event_id"], None
        prediction = json.loads(row["prediction_json"]) if row["prediction_json"] else None
        predicted = prediction["prediction"]["predicted_intent"] if prediction else None
        if event_id:
            pending = c.execute("SELECT id FROM review_queue WHERE event_id = ? AND status = 'PENDING' LIMIT 1", (event_id,)).fetchone()
            review_id = pending[0] if pending else uuid4().hex
            if not pending:
                self.support.repository._enqueue_review(c, review_id, event_id, "ASSISTANT_FEEDBACK", now())
        proposal_id = uuid4().hex
        c.execute("INSERT INTO assistant_activity_feedback VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                  (proposal_id, activity_id, actor["id"], event_id, review_id, predicted, intent, reason,
                   "PENDING_REVIEW" if review_id else "UNLINKED", now()))
        self.audit(c, activity_id, actor, "LABEL_FEEDBACK", reason)
        return {"id": proposal_id, "review_id": review_id, "status": "PENDING_REVIEW" if review_id else "UNLINKED"}

    def propose(self, actor, activity_id, payload, key=None):
        if actor.get("role") != "AGENT" or not scope(actor, "labels:propose"):
            raise SupportError(403, "Không có quyền đề xuất nhãn")
        operation = "feedback:" + activity_id
        key = key or fingerprint(payload)
        with self.support.connect(write=True) as c:
            self.view(actor, activity_id, connection=c)
            receipt = self.support.operation_receipt(c, actor, operation, key, payload)
            if receipt:
                return receipt
            proposal = self.feedback(c, actor, activity_id, payload["intent"], payload["reason"])
            result = self.view(actor, activity_id, connection=c)
            result["proposal"] = proposal
            self.support.save_operation_receipt(c, actor, operation, key, payload, result)
            return result

    def execute(self, actor, key, payload):
        if payload["kind"] not in CAPABILITIES:
            raise SupportError(422, "Chức năng chưa được cung cấp")
        kind, parameters = payload["kind"], payload["parameters"]
        if kind in WRITE_ACTIONS and payload["confirmed"] is not True:
            raise SupportError(422, "Vui lòng xác nhận trước khi thực hiện")
        digest = fingerprint(payload)
        with self.support.connect(write=True) as c:
            receipt = c.execute("SELECT * FROM assistant_activity_receipts WHERE owner_id = ? AND idempotency_key = ?",
                                (actor["id"], key)).fetchone()
            if receipt:
                if receipt["request_hash"] != digest:
                    raise IdempotencyConflict("Mã thực hiện đã được dùng với thông tin khác")
                return json.loads(receipt["response_json"])
            request = c.execute("SELECT * FROM support_requests WHERE id = ? AND owner_id = ?",
                                (payload["request_id"], actor["id"])).fetchone()
            if not request:
                raise SupportError(404, "Không tìm thấy yêu cầu")
            if c.execute("SELECT 1 FROM support_tickets WHERE request_id = ?", (request["id"],)).fetchone():
                raise SupportError(409, "Yêu cầu này đã được chuyển thành hồ sơ hỗ trợ")
            previous = c.execute("SELECT id, kind, parameters_json FROM assistant_activities WHERE request_id = ?", (request["id"],)).fetchone()
            if previous:
                if previous["kind"] != kind or json.loads(previous["parameters_json"]) != parameters:
                    raise SupportError(409, "Yêu cầu này đã được thực hiện với thông tin khác")
                result = self.view(actor, previous["id"], connection=c)
            else:
                data, status = self.perform(c, actor, kind, parameters)
                activity_id, timestamp = "HD-" + uuid4().hex[:12].upper(), now()
                c.execute("""INSERT INTO assistant_activities (
                    id, owner_id, request_id, kind, status, parameters_json, result_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", (activity_id, actor["id"], request["id"], kind,
                        status, json.dumps(parameters), json.dumps(data), timestamp, timestamp))
                self.audit(c, activity_id, actor, "CREATED")
                self.support.selection(c, actor, request, kind, payload.get("selection_source"))
                if json.loads(request["routing_json"])["flow"] != kind:
                    self.feedback(c, actor, activity_id, kind, "Người dùng chọn lại chức năng trước khi thực hiện")
                result = self.view(actor, activity_id, connection=c)
            c.execute("INSERT INTO assistant_activity_receipts VALUES (?, ?, ?, ?)",
                      (actor["id"], key, digest, json.dumps(result)))
            return result

    def perform(self, c, actor, kind, p):
        fields = {"reminder": {"title", "due_at"}, "todo_list_update": {"title"},
                  "pto_request": {"start_date", "end_date", "reason"}, "flight_status": {"flight_number"},
                  "restaurant_reservation": {"restaurant_id", "date", "time", "guests"},
                  "cancel_reservation": {"reservation_id"}, "calculator": {"expression"},
                  "measurement_conversion": {"value", "from_unit", "to_unit"},
                  "distance": {"origin_id", "destination_id"},
                  "repeat": {"activity_id"} if "activity_id" in p else set()}
        if set(p) != fields.get(kind, set()):
            raise SupportError(422, "Thông tin bổ sung không đúng chức năng đã chọn")
        if any(not isinstance(value, str) for key, value in p.items() if key not in {"guests", "value"}):
            raise SupportError(422, "Trường thông tin văn bản không đúng định dạng")
        if kind == "distance":
            origin, destination = text(p, "origin_id", 100), text(p, "destination_id", 100)
            if origin not in distance.LOCATIONS or destination not in distance.LOCATIONS:
                raise SupportError(422, "Hãy chọn địa điểm trong danh sách demo", "UNKNOWN_DEMO_LOCATION")
            kilometres = 0.0 if origin == destination else distance.DISTANCES_KM.get(frozenset((origin, destination)))
            if kilometres is None:
                raise SupportError(404, "Chưa có khoảng cách demo cho hai địa điểm này. Hãy chọn cặp khác hoặc chuyển nhân viên hỗ trợ.", "DISTANCE_NOT_AVAILABLE")
            return {"origin": {"id": origin, "name": distance.LOCATIONS[origin]},
                    "destination": {"id": destination, "name": distance.LOCATIONS[destination]},
                    "distance_km": kilometres, "data_version": distance.VERSION,
                    "message": "Khoảng cách minh họa giữa các địa điểm giả lập; không phải chỉ đường hoặc số đo thực tế."}, "DONE"
        if kind == "repeat":
            source_id = text(p, "activity_id", 100) if "activity_id" in p else None
            if source_id:
                source = c.execute("SELECT * FROM assistant_activities WHERE id=? AND owner_id=?",
                                   (source_id, actor["id"])).fetchone()
                if not source:
                    raise SupportError(404, "Không tìm thấy hoạt động của bạn", "REPEAT_SOURCE_NOT_FOUND")
                if source["kind"] == "repeat":
                    raise SupportError(422, "Hãy chọn hoạt động gốc để đọc lại kết quả", "REPEAT_SOURCE_INVALID")
            else:
                source = c.execute("""SELECT * FROM assistant_activities WHERE owner_id=? AND kind != 'repeat'
                    ORDER BY created_at DESC,id DESC LIMIT 1""", (actor["id"],)).fetchone()
                if not source:
                    raise SupportError(404, "Chưa có kết quả hoạt động để nhắc lại. Hãy thực hiện một tra cứu trước hoặc chuyển nhân viên hỗ trợ.", "REPEAT_HISTORY_EMPTY")
            return {"source_activity_id": source["id"], "source_kind": source["kind"],
                    "source_title": CAPABILITIES[source["kind"]][1], "source_status": source["status"],
                    "source_created_at": source["created_at"], "source_updated_at": source["updated_at"],
                    "read_at": now(), "source_result": json.loads(source["result_json"]),
                    "message": "Đây là kết quả đã lưu; không chạy lại thao tác. Trạng thái được ghi nhận tại thời điểm đọc lại."}, "DONE"
        if kind == "meeting_schedule":
            return {"items": [dict(row) for row in c.execute("SELECT title, starts_at, location FROM assistant_meetings WHERE owner_id = ? ORDER BY starts_at", (actor["id"],))]}, "DONE"
        if kind in {"pto_balance", "pto_request_status"}:
            leaves = [dict(row) for row in c.execute("SELECT id, status, parameters_json FROM assistant_activities WHERE owner_id = ? AND kind = 'pto_request'", (actor["id"],))]
            return {"days_available_demo": 12, "requests": [{"id": row["id"], "status": row["status"], **json.loads(row["parameters_json"])} for row in leaves]}, "DONE"
        if kind == "pto_request":
            try:
                start, end = date.fromisoformat(p["start_date"]), date.fromisoformat(p["end_date"])
                if not datetime.now(ZONE).date() <= start <= end or (end - start).days >= 12:
                    raise ValueError("date range")
            except (ValueError, TypeError) as exc:
                raise SupportError(422, "Khoảng nghỉ phải từ hôm nay trở đi, tối đa 12 ngày") from exc
            return {"start_date": start.isoformat(), "end_date": end.isoformat(), "reason": text(p, "reason", 500),
                    "message": "Đơn demo đã được tiếp nhận, đang chờ xét duyệt"}, "PENDING"
        if kind in {"reminder", "todo_list_update"}:
            data = {"title": text(p, "title")}
            if kind == "reminder":
                try:
                    due = datetime.fromisoformat(p["due_at"])
                    if due.tzinfo is None or due <= datetime.now(due.tzinfo):
                        raise ValueError("not future")
                except (ValueError, TypeError) as exc:
                    raise SupportError(422, "Thời điểm nhắc cần có múi giờ và ở tương lai") from exc
                data["due_at"] = due.isoformat()
                data["delivery"] = "Chỉ lưu trong ứng dụng; chưa gửi thông báo nền"
            return data, "ACTIVE"
        if kind in {"todo_list", "shopping_list"}:
            items = [{"title": "Mang tài liệu cho chuyến công tác", "source": "demo"}] if kind == "todo_list" else [{"title": "Sổ tay, bút và chai nước", "source": "demo"}]
            if kind == "todo_list":
                items += [json.loads(row[0]) for row in c.execute("SELECT result_json FROM assistant_activities WHERE owner_id = ? AND kind = 'todo_list_update' AND status = 'ACTIVE'", (actor["id"],))]
            return {"items": items}, "DONE"
        if kind == "flight_status":
            row = c.execute("SELECT * FROM assistant_flights WHERE number = ?", (text(p, "flight_number", 12).upper(),)).fetchone()
            if not row:
                raise SupportError(404, "Không có chuyến bay này trong dữ liệu demo")
            return dict(row), "DONE"
        if kind == "restaurant_suggestion":
            return {"items": [dict(row) for row in c.execute("SELECT * FROM assistant_restaurants")]}, "DONE"
        if kind == "restaurant_reservation":
            restaurant = c.execute("SELECT * FROM assistant_restaurants WHERE id = ?", (p["restaurant_id"],)).fetchone()
            try:
                day = date.fromisoformat(p["date"])
                clock = datetime.strptime(p["time"], "%H:%M").replace(tzinfo=ZONE).time()
                if datetime.combine(day, clock, tzinfo=ZONE) <= datetime.now(ZONE) or type(p["guests"]) is not int or not 1 <= p["guests"] <= 12:
                    raise ValueError("invalid booking")
            except (ValueError, TypeError) as exc:
                raise SupportError(422, "Kiểm tra ngày, giờ và số người (1–12)") from exc
            if not restaurant:
                raise SupportError(404, "Nhà hàng không có trong danh sách demo")
            return {"restaurant": dict(restaurant), "date": p["date"], "time": p["time"], "guests": p["guests"],
                    "message": "Đặt bàn giả lập đã được xác nhận trong ứng dụng"}, "CONFIRMED"
        if kind == "cancel_reservation":
            row = c.execute("SELECT * FROM assistant_activities WHERE id = ? AND owner_id = ? AND kind = 'restaurant_reservation'",
                            (p["reservation_id"], actor["id"])).fetchone()
            if not row:
                raise SupportError(404, "Không tìm thấy đặt bàn của bạn")
            if row["status"] != "CONFIRMED":
                raise SupportError(409, "Đặt bàn không còn hiệu lực")
            c.execute("UPDATE assistant_activities SET status = 'CANCELLED', version = version + 1, updated_at = ? WHERE id = ?", (now(), row["id"]))
            self.audit(c, row["id"], actor, "CANCELLED", "Người dùng xác nhận hủy đặt bàn")
            return {"reservation_id": row["id"], "message": "Đã hủy đặt bàn demo"}, "DONE"
        if kind == "balance":
            return {"items": [dict(row) for row in c.execute("SELECT title, amount, currency FROM assistant_accounts WHERE owner_id = ?", (actor["id"],))],
                    "source": "Số dư giả lập"}, "DONE"
        if kind in {"transactions", "spending_history"}:
            return {"items": self.support.transactions(actor["id"]), "currency": "VND", "source": "Dữ liệu tài chính giả lập"}, "DONE"
        if kind in {"time", "date"}:
            return {"timezone": "Asia/Ho_Chi_Minh", "value": datetime.now(ZONE).isoformat()}, "DONE"
        if kind == "calculator":
            return {"expression": p["expression"], "value": calculate(p["expression"])}, "DONE"
        if kind == "measurement_conversion":
            units = {"km": ("length", 1000), "m": ("length", 1), "cm": ("length", .01),
                     "kg": ("mass", 1000), "g": ("mass", 1)}
            source, target = units.get(p["from_unit"]), units.get(p["to_unit"])
            if source is None or target is None or source[0] != target[0] or type(p["value"]) not in (int, float):
                raise SupportError(422, "Đơn vị phải cùng nhóm độ dài hoặc khối lượng")
            if not -1e12 < p["value"] < 1e12:
                raise SupportError(422, "Giá trị vượt giới hạn")
            return {"value": p["value"] * source[1] / target[1], "unit": p["to_unit"]}, "DONE"
        if CAPABILITIES[kind][0] == "small_talk":
            messages = {
                "greeting": "Chào bạn! Mình có thể giúp bạn xem lịch, tạo nhắc việc hoặc đặt bàn demo. Bạn muốn bắt đầu với việc gì?",
                "what_is_your_name": "Mình là Luma, trợ lý cá nhân đa dịch vụ demo.",
                "are_you_a_bot": "Mình là trợ lý phần mềm. Các quy trình đang dùng dữ liệu giả lập và cần bạn kiểm tra trước khi thực hiện.",
                "thank_you": "Rất vui được giúp bạn. Kết quả công việc được lưu trong Hoạt động của tôi.",
                "goodbye": "Tạm biệt bạn! Bạn có thể quay lại xem các hoạt động đã lưu bất cứ lúc nào.",
            }
            return {"message": messages.get(kind, "Bạn có thể xem lịch, tạo nhắc việc, tra chuyến bay, đặt bàn và xem giao dịch. Mỗi lần hãy gửi một yêu cầu.")}, "DONE"
        return {"message": "Thao tác điều khiển đã được ghi nhận. Hủy form trước khi xác nhận không hủy hoạt động đã tạo; để hủy đặt bàn, hãy chọn đúng hồ sơ và xác nhận hủy."}, "DONE"

    def cancel(self, actor, activity_id, version):
        with self.support.connect(write=True) as c:
            activity = self.view(actor, activity_id, connection=c)
            if activity["status"] == "CANCELLED":
                return activity
            if activity["version"] != version:
                raise SupportError(409, "Hoạt động đã thay đổi. Vui lòng làm mới")
            if not activity["cancellable"]:
                raise SupportError(409, "Hoạt động này không thể hủy")
            c.execute("UPDATE assistant_activities SET status = 'CANCELLED', version = version + 1, updated_at = ? WHERE id = ?", (now(), activity_id))
            self.audit(c, activity_id, actor, "CANCELLED", "Người dùng xác nhận hủy")
            return self.view(actor, activity_id, connection=c)
