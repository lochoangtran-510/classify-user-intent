from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from apps.dashboard.client import DashboardAPIError

APP = Path(__file__).resolve().parents[1] / "apps/dashboard/streamlit_app.py"


def test_hosted_login_blocks_api_until_correct_password(monkeypatch):
    monkeypatch.setenv("INTENT_DEMO_AUTH_REQUIRED", "1")
    monkeypatch.setenv("INTENT_DEMO_PASSWORD", "test-only-password")
    with patch("apps.dashboard.client.request_api", side_effect=mock_api("mock")) as api:
        app = AppTest.from_file(APP, default_timeout=15).run()
        assert not api.called
        app.text_input[0].set_value("wrong")
        app.button[0].click().run()
        assert not api.called
        app.text_input[0].set_value("test-only-password")
        app.button[0].click().run()
        assert not app.exception
        assert api.called


def test_hosted_login_without_secret_fails_closed(monkeypatch):
    monkeypatch.setenv("INTENT_DEMO_AUTH_REQUIRED", "1")
    monkeypatch.delenv("INTENT_DEMO_PASSWORD", raising=False)
    with patch("apps.dashboard.client.request_api") as api:
        app = AppTest.from_file(APP, default_timeout=15).run()
        assert not api.called
        assert app.error


def state(backend="batch_replay"):
    return {"mode": {"model_backend": backend, "model_version": "v0"},
            "counts": {"prediction_events": 1, "review_queue": 1},
            "monitoring": [], "retrain_jobs": [], "experiment": None,
            "registry": {"available": True, "backend": "local", "model_name": "fixture",
                         "champion": None, "candidate": None, "versions": []}}


def mock_api(backend="batch_replay"):
    reviews = [{"event_id": "event-1", "text": "Hello", "status": "PENDING",
                "predicted_intent": "greeting", "selection_stratum": "AUDIT"}]

    def handle(method, path, payload=None, **kwargs):
        if method == "POST":
            if path == "/predict":
                return {"intent": "fixture", "ood": False, "latency_ms": 12.0}
            if path == "/reviews/event-1/complete":
                reviews[0].update(status="REVIEWED", human_label=payload["label"])
            return {"status": "REVIEWED"}
        if path == "/dashboard/state":
            return state(backend)
        if path == "/dashboard/experiments":
            return {"comparisons": [{"variant": "R10", "run_id": "fixture", "decision": {
                "accepted": False, "gates": {"G4_ood": {"accepted": False, "reasons": ["paired_f1_delta_lcb"]}},
                "estimates": {"old": {"champion_macro_f1": .98, "candidate_macro_f1": .97},
                              "new": {"candidate_macro_f1": {"point": .96}},
                              "ood": {"champion_f1": .87, "candidate_f1": .84,
                                      "delta_f1": {"point": -.03, "lower": -.04, "upper": -.02}},
                              "serving": {"candidate_p95_latency_ms": 625}},
            }}], "errors": []}
        if path.startswith("/reviews/queue?"):
            pending = [row for row in reviews if row["status"] == "PENDING"]
            return {"items": pending, "total": len(pending), "pending_total": len(pending)}
        if path.startswith("/reviews"):
            return reviews
        if path.startswith("/events"):
            return [{"timestamp": "2026-09-08T10:00:00+07:00", "text": "Hello", "is_ood": False,
                     "ood_score": 0.1, "prediction": {"predicted_intent": "greeting",
                                                      "confidence": .9, "model_version": "v0"}}]
        raise AssertionError(path)
    return handle


def test_batch_pages_render_and_never_mutate_on_rerun():
    with patch("apps.dashboard.client.request_api", side_effect=mock_api()) as api:
        app = AppTest.from_file(APP, default_timeout=15).run()
        for page in ["Tổng quan", "Luồng request", "Review", "Thực nghiệm & model"]:
            app.sidebar.radio[0].set_value(page).run()
            assert not app.exception
            if page == "Luồng request":
                assert all(button.disabled for button in app.button if button.label in
                           {"Gửi request", "Chạy monitoring"})
            if page == "Review":
                assert all(widget.label != "Nhãn intent được xác nhận" for widget in app.text_input)
        assert all(call.args[0] == "GET" for call in api.call_args_list)


def test_predict_and_review_submit_once_and_forms_do_not_replay_posts():
    with patch("apps.dashboard.client.request_api", side_effect=mock_api("mock")) as api:
        app = AppTest.from_file(APP, default_timeout=15).run()
        app.sidebar.radio[0].set_value("Luồng request").run()
        app.text_area[0].set_value("Hello")
        next(button for button in app.button if button.label == "Gửi request").click().run()
        assert not app.exception
        app.run()
        assert len([call for call in api.call_args_list if call.args[:2] == ("POST", "/predict")]) == 1
        app.sidebar.radio[0].set_value("Review").run()
        app.text_input(key="review_label_event-1").set_value("greeting")
        next(button for button in app.button if button.label == "Lưu và sang mẫu tiếp theo").click().run()
        assert not app.exception
        posts = [call for call in api.call_args_list if call.args[0] == "POST"]
        assert len(posts) == 2
        assert posts[1].args[2] == {"label": "greeting", "result": "EXISTING_INTENT"}


def test_prediction_retry_keeps_key_until_success_then_starts_new_request():
    received = []
    respond = mock_api("mock")

    def handle(method, path, payload=None, **kwargs):
        if method == "POST" and path == "/predict":
            received.append((payload, kwargs["idempotency_key"]))
            if len(received) == 1:
                raise DashboardAPIError("Response lost after server commit")
        return respond(method, path, payload)

    with patch("apps.dashboard.client.request_api", side_effect=handle):
        app = AppTest.from_file(APP, default_timeout=15).run()
        app.sidebar.radio[0].set_value("Luồng request").run()
        app.text_area[0].set_value("Hello")
        for _ in range(3):
            next(button for button in app.button if button.label == "Gửi request").click().run()
            assert not app.exception
        assert received[0] == received[1]
        assert received[2][1] != received[1][1]


def test_api_outage_is_visible_without_fake_metrics():
    with patch("apps.dashboard.client.request_api", side_effect=DashboardAPIError("Backend offline")):
        app = AppTest.from_file(APP, default_timeout=15).run()
        assert not app.exception
        assert "Backend offline" in app.error[0].value
        assert not app.metric


def review_api(count=3, *, fail_once=False):
    rows = [{"event_id": f"review-{i:02}", "text": f"Request {i:02}: connect wallet",
             "status": "PENDING", "predicted_intent": "wallet", "selection_stratum": "DISCOVERY"}
            for i in range(count)]
    fallback = mock_api("mock")
    posts = []

    def handle(method, path, payload=None, **kwargs):
        if method == "POST" and path.startswith("/reviews/"):
            posts.append((path, payload))
            if fail_once and len(posts) == 1:
                raise DashboardAPIError("Review chưa lưu được")
            event_id = path.split("/")[2]
            row = next(row for row in rows if row["event_id"] == event_id)
            row.update(status="REVIEWED", human_label=payload["label"])
            return {"status": "REVIEWED"}
        if path.startswith("/reviews/queue?"):
            query = parse_qs(urlsplit(path).query)
            offset, limit = int(query["offset"][0]), int(query["limit"][0])
            search = query.get("search", [""])[0].lower()
            pending = [row for row in rows if row["status"] == "PENDING"]
            matches = [row for row in pending if search in row["text"].lower()
                       or search in row["predicted_intent"].lower()]
            return {"items": matches[offset:offset + limit], "total": len(matches),
                    "pending_total": len(pending)}
        if path.startswith("/reviews?"):
            return rows[-50:]
        return fallback(method, path, payload, **kwargs)

    return handle, posts


def review_app():
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.sidebar.radio[0].set_value("Review").run()
    return app


def submit_review(app):
    next(button for button in app.button if button.label == "Lưu và sang mẫu tiếp theo").click().run()


def test_review_shows_sentence_advances_and_resets_label_and_result():
    handle, posts = review_api()
    with patch("apps.dashboard.client.request_api", side_effect=handle):
        app = review_app()
        assert "Request 00: connect wallet" in app.selectbox(key="review_selected").options[0]
        app.text_input(key="review_label_review-00").set_value("new_wallet")
        app.selectbox(key="review_result_review-00").select("NEW_INTENT")
        submit_review(app)
        assert not app.exception
        assert app.selectbox(key="review_selected").value == "review-01"
        assert app.text_input(key="review_label_review-01").value == ""
        assert app.selectbox(key="review_result_review-01").value == "EXISTING_INTENT"
        assert posts == [("/reviews/review-00/complete", {"label": "new_wallet", "result": "NEW_INTENT"})]
        app.run()
        assert len(posts) == 1


def test_review_failure_keeps_sample_and_label_for_retry():
    handle, posts = review_api(fail_once=True)
    with patch("apps.dashboard.client.request_api", side_effect=handle):
        app = review_app()
        app.text_input(key="review_label_review-00").set_value("wallet")
        submit_review(app)
        assert not app.exception and app.error
        assert app.selectbox(key="review_selected").value == "review-00"
        assert app.text_input(key="review_label_review-00").value == "wallet"
        submit_review(app)
        assert not app.exception
        assert app.selectbox(key="review_selected").value == "review-01"
        assert len(posts) == 2 and posts[0] == posts[1]


def test_review_pagination_clamps_after_saving_last_sample_on_last_page():
    handle, posts = review_api(count=26)
    with patch("apps.dashboard.client.request_api", side_effect=handle):
        app = review_app()
        next(button for button in app.button if button.label == "Trang sau").click().run()
        assert app.selectbox(key="review_selected").value == "review-25"
        app.text_input(key="review_label_review-25").set_value("wallet")
        submit_review(app)
        assert not app.exception
        assert app.selectbox(key="review_selected").value == "review-00"
        assert next(button for button in app.button if button.label == "Trang trước").disabled
        assert next(button for button in app.button if button.label == "Trang sau").disabled
        assert len(posts) == 1


def test_review_search_resets_page_and_handles_no_matches_without_writes():
    handle, posts = review_api(count=26)
    with patch("apps.dashboard.client.request_api", side_effect=handle):
        app = review_app()
        next(button for button in app.button if button.label == "Trang sau").click().run()
        app.text_input(key="review_search_text").set_value("Request 00")
        next(button for button in app.button if button.label == "Tìm kiếm").click().run()
        assert not app.exception
        assert app.selectbox(key="review_selected").value == "review-00"
        assert next(button for button in app.button if button.label == "Trang trước").disabled
        app.text_input(key="review_search_text").set_value("no matching sentence")
        next(button for button in app.button if button.label == "Tìm kiếm").click().run()
        assert not app.exception
        assert not any(widget.label == "Mẫu cần review" for widget in app.selectbox)
        assert any("Không có mẫu khớp" in info.value for info in app.info)
        assert not posts


def test_review_true_oos_needs_no_label_and_reports_empty_queue():
    handle, posts = review_api(count=1)
    with patch("apps.dashboard.client.request_api", side_effect=handle):
        app = review_app()
        app.selectbox(key="review_result_review-00").select("TRUE_OOS")
        submit_review(app)
        assert not app.exception
        assert posts[0][1] == {"label": "oos", "result": "TRUE_OOS"}
        assert any("Đã hết mẫu chờ" in success.value for success in app.success)


def test_review_blank_label_does_not_save_or_advance():
    handle, posts = review_api()
    with patch("apps.dashboard.client.request_api", side_effect=handle):
        app = review_app()
        app.text_input(key="review_label_review-00").set_value("   ")
        submit_review(app)
        assert not app.exception and app.warning
        assert app.selectbox(key="review_selected").value == "review-00"
        assert not posts


def test_stream_controls_do_not_start_again_on_refresh():
    info = {"enabled": True, "status": "IDLE", "events_processed": 0}
    fallback = mock_api("modal_prototype")
    def api_handler(method, path, payload=None):
        if path == "/dashboard/state":
            current = state("modal_prototype")
            current["stream"] = dict(info)
            current["mode"]["managed_stream"] = bool(info.get("session_id"))
            current["mode"]["stream_source"] = info.get("mode")
            return current
        if path == "/stream/status":
            return dict(info)
        if path == "/stream/start":
            info.update(status="RUNNING", session_id="fixture", **payload)
            return dict(info)
        if path == "/stream/stop":
            info.update(status="STOPPED")
            return dict(info)
        return fallback(method, path, payload)
    with patch("apps.dashboard.client.request_api", side_effect=api_handler) as api:
        app = AppTest.from_file(APP, default_timeout=15).run()
        app.sidebar.radio[0].set_value("Luồng request").run()
        next(b for b in app.button if b.label == "Bắt đầu phiên mới").click().run()
        app.run()
        assert not app.exception
        assert next(b for b in app.button if b.label == "Bắt đầu phiên mới").disabled
        assert len([c for c in api.call_args_list if c.args[:2] == ("POST", "/stream/start")]) == 1
        next(b for b in app.button if b.label == "Dừng stream").click().run()
        assert not app.exception
        assert next(b for b in app.button if b.label == "Dừng stream").disabled
