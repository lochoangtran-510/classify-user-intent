from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from apps.assistant.staff_client import AssistantClient, WorkspaceError
from tests.test_support_portal import app as support_app_fixture

app = support_app_fixture


def test_staff_can_claim_update_and_propose_review_without_changing_prediction(app):
    store = app.state.support_store
    actor = {"id": "customer-linh", "role": "CUSTOMER"}
    request = store.save_request(actor["id"], "ticket-request", "My card is damaged", {"flow": "damaged_card"})
    ticket = store.create_ticket(actor, "ticket", {"request_id": request["id"], "flow": "damaged_card",
                                                "card_id": "card-linh-1", "note": "Tôi cần kiểm tra", "confirmed": True})
    request2 = store.save_request(actor["id"], "activity-request", "Show my meetings", {"flow": "meeting_schedule"})
    activity = app.state.activity_store.execute(actor, "activity", {"request_id": request2["id"], "kind": "meeting_schedule", "parameters": {}, "confirmed": False})
    with TestClient(app) as http:
        def request_api(self, method, path, payload=None):
            headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
            result = http.request(method, path, json=payload, headers=headers)
            if result.is_error:
                raise WorkspaceError(str(result.json()))
            return result.json()
        with patch.object(AssistantClient, "request", request_api):
            at = AppTest.from_file(str(Path(__file__).parents[1] / "apps/assistant/agent_app.py")).run()
            assert not at.exception
            at.button[0].click().run()
            assert not at.exception
            assert activity["id"] in at.selectbox[0].options[0]
            at.text_area[0].set_value("Đã kiểm tra yêu cầu đa domain")
            next(button for button in at.button if button.label == "Gửi để review").click().run()
            assert not at.exception
            assert app.state.activity_store.view({"id": "agent-mai", "role": "AGENT"}, activity["id"])["feedback"]
            at.sidebar.radio[0].set_value("Hồ sơ hỗ trợ").run()
            next(button for button in at.button if button.label == "Nhận xử lý").click().run()
            assert not at.exception
            at.text_area[0].set_value("Đang kiểm tra thẻ demo")
            next(button for button in at.button if button.label == "Cập nhật trạng thái").click().run()
            assert not at.exception
            assert store.ticket({"id": "agent-mai", "role": "AGENT"}, ticket["id"])["status"] == "IN_PROGRESS"
            at.sidebar.radio[0].set_value("Danh mục chức năng").run()
            assert not at.exception
            assert len(at.expander) == 10


def test_operator_workspace_shows_aggregates_without_customer_lists(app):
    with TestClient(app) as http:
        def request_api(self, method, path, payload=None):
            headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
            result = http.request(method, path, json=payload, headers=headers)
            result.raise_for_status()
            return result.json()
        with patch.object(AssistantClient, "request", request_api):
            at = AppTest.from_file(str(Path(__file__).parents[1] / "apps/assistant/agent_app.py")).run()
            at.selectbox[0].select("operator-demo")
            at.button[0].click().run()
            assert not at.exception
            assert at.sidebar.radio[0].options == ["Chỉ số vận hành"]
            assert len(at.dataframe) == 1
            assert len(at.metric) == 2
