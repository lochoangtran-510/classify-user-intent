"""Versioned product capabilities, independent of the model's domain taxonomy."""

from dataclasses import replace

from intent_mlops.inference.gateway import MockModelGateway

ROUTING_VERSION = "card-support-v1"
FLOWS = {
    "lost_card": {"intent": "report_lost_card", "title": "Báo mất thẻ", "department": "CARD_SECURITY"},
    "damaged_card": {"intent": "damaged_card", "title": "Yêu cầu thay thẻ hỏng", "department": "CARD_SERVICES"},
    "declined_card": {"intent": "card_declined", "title": "Kiểm tra giao dịch bị từ chối", "department": "CARD_PAYMENTS"},
    "manual": {"intent": None, "title": "Chuyển nhân viên hỗ trợ", "department": "GENERAL_SUPPORT"},
}
INTENT_TO_FLOW = {value["intent"]: key for key, value in FLOWS.items() if value["intent"]}


def route(event):
    intent = event.prediction.predicted_intent
    kind = "REJECTED" if event.is_ood else "SUPPORTED" if intent in INTENT_TO_FLOW else "UNSUPPORTED"
    flow = INTENT_TO_FLOW[intent] if kind == "SUPPORTED" else "manual"
    return {"version": ROUTING_VERSION, "kind": kind, "flow": flow, **FLOWS[flow]}


class SupportDemoGateway(MockModelGateway):
    """Deterministic UI fixture only. Never presented as a trained model."""

    def predict(self, text):
        original = super().predict(text)
        normalized = text.casefold()
        examples = [
            ("repeat", ("repeat", "nhắc lại", "đọc lại")),
            ("distance", ("distance", "how far", "khoảng cách", "bao xa")),
            ("report_lost_card", ("lost", "stolen", "mất thẻ")),
            ("damaged_card", ("damaged", "broken", "thẻ hỏng")),
            ("card_declined", ("declined", "rejected", "từ chối")),
            ("cancel_reservation", ("cancel my reservation", "cancel reservation", "hủy đặt bàn")),
            ("restaurant_suggestion", ("suggest a restaurant", "find a restaurant")),
            ("restaurant_reservation", ("restaurant", "reservation")),
            ("meeting_schedule", ("meeting", "lịch họp")),
            ("pto_request_status", ("leave status", "status of my leave")),
            ("pto_balance", ("days off", "leave balance", "ngày phép")),
            ("pto_request", ("request leave", "time off", "xin nghỉ")),
            ("reminder", ("remind", "nhắc")),
            ("shopping_list", ("shopping list", "mua sắm")),
            ("todo_list_update", ("add a task", "thêm việc")),
            ("todo_list", ("to do", "todo", "việc cần làm")),
            ("flight_status", ("flight", "chuyến bay")),
            ("spending_history", ("spending history",)),
            ("transactions", ("transaction", "giao dịch")),
            ("calculator", ("calculate", "tính toán")),
            ("measurement_conversion", ("convert", "đổi đơn vị")),
            ("order_status", ("my order", "đơn hàng")),
            ("time", ("what time", "mấy giờ")),
            ("date", ("what date", "ngày hôm nay")),
            ("cancel", ("cancel", "hủy thao tác")),
            ("what_is_your_name", ("your name",)),
            ("are_you_a_bot", ("are you a bot",)),
            ("thank_you", ("thank you",)),
            ("goodbye", ("goodbye",)),
            ("what_can_i_ask_you", ("hello", "help me", "xin chào", "what can i ask")),
            ("balance", ("balance", "số dư")),
        ]
        for intent, words in examples:
            if any(word in normalized for word in words):
                return replace(original, predicted_domain="discovered", predicted_intent=intent,
                               confidence=.96, probabilities={intent: .96, "oos": .04})
        return original
