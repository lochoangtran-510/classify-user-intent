import json

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.support.routing import FLOWS as CARD_FLOWS

CATALOG = json.loads((PROJECT_ROOT / "configs/assistant_capabilities_v1.json").read_text())
DOMAINS = {
    "work": "Công việc", "home": "Đời sống", "travel": "Du lịch",
    "auto_and_commute": "Di chuyển & xe", "kitchen_and_dining": "Ăn uống",
    "banking": "Tài chính", "credit_cards": "Thẻ & hỗ trợ",
    "utility": "Tiện ích", "small_talk": "Trò chuyện", "meta": "Điều khiển",
}
CAPABILITIES = {
    "meeting_schedule": ("work", "Xem lịch họp", False),
    "pto_balance": ("work", "Xem ngày phép", False),
    "pto_request": ("work", "Tạo đơn nghỉ phép", True),
    "pto_request_status": ("work", "Theo dõi đơn nghỉ phép", False),
    "reminder": ("home", "Tạo nhắc việc", True),
    "todo_list": ("home", "Xem việc cần làm", False),
    "todo_list_update": ("home", "Thêm việc cần làm", True),
    "shopping_list": ("home", "Xem danh sách mua sắm", False),
    "flight_status": ("travel", "Tra chuyến bay", False),
    "distance": ("auto_and_commute", "Tra khoảng cách demo", False),
    "repeat": ("meta", "Nhắc lại kết quả đã lưu", False),
    "restaurant_suggestion": ("kitchen_and_dining", "Khám phá nhà hàng", False),
    "restaurant_reservation": ("kitchen_and_dining", "Đặt bàn nhà hàng", True),
    "cancel_reservation": ("kitchen_and_dining", "Hủy đặt bàn", True),
    "balance": ("banking", "Xem số dư demo", False),
    "transactions": ("banking", "Xem giao dịch", False),
    "spending_history": ("banking", "Xem lịch sử chi tiêu", False),
    "time": ("utility", "Xem giờ hiện tại", False),
    "date": ("utility", "Xem ngày hôm nay", False),
    "calculator": ("utility", "Tính toán", False),
    "measurement_conversion": ("utility", "Đổi đơn vị", False),
    **{key: ("small_talk", title, False) for key, title in {
        "greeting": "Chào trợ lý", "what_can_i_ask_you": "Phạm vi hỗ trợ",
        "what_is_your_name": "Tên trợ lý", "are_you_a_bot": "Tìm hiểu trợ lý",
        "thank_you": "Gửi lời cảm ơn", "goodbye": "Chào tạm biệt",
    }.items()},
}
WRITE_ACTIONS = {key for key, value in CAPABILITIES.items() if value[2]}
CARD_INTENTS = {value["intent"]: key for key, value in CARD_FLOWS.items() if value["intent"]}


def route_selection(flow):
    """Explicit choices have no model suggestion or prediction event."""
    if flow in CARD_FLOWS:
        return {"version": CATALOG["version"], "kind": "USER_SELECTION", "flow": flow,
                "domain": "credit_cards" if flow != "manual" else None, **CARD_FLOWS[flow]}
    if flow not in CAPABILITIES:
        raise ValueError("Chức năng chưa được cung cấp")
    domain, title, confirmation = CAPABILITIES[flow]
    return {"version": CATALOG["version"], "kind": "USER_SELECTION", "flow": flow,
            "domain": domain, "title": title, "requires_confirmation": confirmation}


def route_request(event):
    intent = event.prediction.predicted_intent
    domain = CATALOG["intent_to_domain"].get(intent)
    enabled = intent in CAPABILITIES or intent in CARD_INTENTS
    kind = "REJECTED" if event.is_ood else "SUPPORTED" if enabled else "UNSUPPORTED"
    if kind != "SUPPORTED":
        return {"version": CATALOG["version"], "kind": kind, "flow": "manual", "domain": domain,
                "title": "Chuyển nhân viên hỗ trợ", "department": "GENERAL_SUPPORT"}
    if intent in CARD_INTENTS:
        flow = CARD_INTENTS[intent]
        return {"version": CATALOG["version"], "kind": kind, "flow": flow, "domain": "credit_cards",
                **CARD_FLOWS[flow]}
    domain, title, confirmation = CAPABILITIES[intent]
    return {"version": CATALOG["version"], "kind": kind, "flow": intent, "domain": domain,
            "title": title, "requires_confirmation": confirmation}


def catalog():
    return {"version": CATALOG["version"], "model_reference_label_count": len(CATALOG["intent_to_domain"]),
            "domains": [{"id": key, "title": title, "capabilities": [
                {"intent": name, "title": value[1], "requires_confirmation": value[2]}
                for name, value in CAPABILITIES.items() if value[0] == key]
                + ([{"intent": value["intent"], "title": value["title"], "requires_confirmation": True}
                    for name, value in CARD_FLOWS.items() if name != "manual"] if key == "credit_cards" else [])}
                for key, title in DOMAINS.items()]}
