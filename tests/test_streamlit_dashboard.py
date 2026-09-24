from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from apps.dashboard.client import DashboardAPIError

APP = Path(__file__).resolve().parents[1] / "apps/dashboard/streamlit_app.py"


def test_hosted_login_blocks_api_until_correct_password(monkeypatch):
    monkeypatch.setenv("INTENT_DEMO_AUTH_REQUIRED", "1")
    monkeypatch.setenv("INTENT_DEMO_PASSWORD", "test-only-password")
    with patch("apps.dashboard.client.request_api", side_effect=mock_api("mock")) as api:
        app = AppTest.from_file(APP).run()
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
        app = AppTest.from_file(APP).run()
        assert not api.called
        assert app.error


def state(backend="batch_replay"):
    return {"mode": {"model_backend": backend, "model_version": "v0"},
            "counts": {"prediction_events": 1, "review_queue": 1},
            "monitoring": [], "retrain_jobs": [], "experiment": None,
            "registry": {"available": True, "backend": "local", "model_name": "fixture",
                         "champion": None, "candidate": None, "versions": []}}


def mock_api(backend="batch_replay"):
    def handle(method, path, payload=None):
        if method == "POST":
            if path == "/predict":
                return {"intent": "fixture", "ood": False, "latency_ms": 12.0}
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
        if path.startswith("/reviews"):
            return [{"event_id": "event-1", "text": "Hello", "status": "PENDING",
                     "predicted_intent": "greeting", "selection_stratum": "AUDIT"}]
        if path.startswith("/events"):
            return [{"timestamp": "2026-09-08T10:00:00+07:00", "text": "Hello", "is_ood": False,
                     "ood_score": 0.1, "prediction": {"predicted_intent": "greeting",
                                                      "confidence": .9, "model_version": "v0"}}]
        raise AssertionError(path)
    return handle


def test_batch_pages_render_and_never_mutate_on_rerun():
    with patch("apps.dashboard.client.request_api", side_effect=mock_api()) as api:
        app = AppTest.from_file(APP).run()
        for page in ["Tổng quan", "Luồng request", "Review", "Thực nghiệm & model"]:
            app.sidebar.radio[0].set_value(page).run()
            assert not app.exception
            if page == "Luồng request":
                assert all(button.disabled for button in app.button if button.label in
                           {"Gửi request", "Chạy monitoring"})
            if page == "Review":
                assert not app.text_input
        assert all(call.args[0] == "GET" for call in api.call_args_list)


def test_predict_and_review_submit_once_and_forms_do_not_replay_posts():
    with patch("apps.dashboard.client.request_api", side_effect=mock_api("mock")) as api:
        app = AppTest.from_file(APP).run()
        app.sidebar.radio[0].set_value("Luồng request").run()
        app.text_area[0].set_value("Hello")
        next(button for button in app.button if button.label == "Gửi request").click().run()
        assert not app.exception
        app.run()
        assert len([call for call in api.call_args_list if call.args[:2] == ("POST", "/predict")]) == 1
        app.sidebar.radio[0].set_value("Review").run()
        app.text_input[0].set_value("greeting")
        next(button for button in app.button if button.label == "Lưu nhãn review").click().run()
        assert not app.exception
        posts = [call for call in api.call_args_list if call.args[0] == "POST"]
        assert len(posts) == 2
        assert posts[1].args[2] == {"label": "greeting", "result": "EXISTING_INTENT"}


def test_api_outage_is_visible_without_fake_metrics():
    with patch("apps.dashboard.client.request_api", side_effect=DashboardAPIError("Backend offline")):
        app = AppTest.from_file(APP).run()
        assert not app.exception
        assert "Backend offline" in app.error[0].value
        assert not app.metric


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
        app = AppTest.from_file(APP).run()
        app.sidebar.radio[0].set_value("Luồng request").run()
        next(b for b in app.button if b.label == "Bắt đầu phiên mới").click().run()
        app.run()
        assert not app.exception
        assert next(b for b in app.button if b.label == "Bắt đầu phiên mới").disabled
        assert len([c for c in api.call_args_list if c.args[:2] == ("POST", "/stream/start")]) == 1
        next(b for b in app.button if b.label == "Dừng stream").click().run()
        assert not app.exception
        assert next(b for b in app.button if b.label == "Dừng stream").disabled
