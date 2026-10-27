import httpx
import pytest

from apps.dashboard.client import DashboardAPIError, request_api


@pytest.mark.parametrize("hosted", [False, True])
def test_prediction_client_preserves_explicit_key_when_caller_retries(monkeypatch, hosted):
    if hosted:
        monkeypatch.setenv("INTENT_API_TOKEN", "test-token")
    else:
        monkeypatch.delenv("INTENT_API_TOKEN", raising=False)
    received = []

    def serve(method, url, **kwargs):
        received.append((kwargs["headers"].copy(), kwargs["json"]))
        if len(received) == 1:
            raise httpx.ReadTimeout("response lost")
        return httpx.Response(200, json={"event_id": "same"}, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", serve)
    with pytest.raises(DashboardAPIError):
        request_api("POST", "/predict", {"text": "hello"}, idempotency_key="stable")
    assert request_api("POST", "/predict", {"text": "hello"}, idempotency_key="stable") == {
        "event_id": "same",
    }
    assert received[0] == received[1]
    assert received[0][0]["Idempotency-Key"] == "stable"


def test_local_prediction_client_generates_distinct_keys_for_new_requests(monkeypatch):
    monkeypatch.delenv("INTENT_API_TOKEN", raising=False)
    received = []

    def serve(method, url, **kwargs):
        received.append(kwargs["headers"]["Idempotency-Key"])
        return httpx.Response(200, json={}, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", serve)
    request_api("POST", "/predict", {"text": "hello"})
    request_api("POST", "/predict", {"text": "hello"})
    assert len(received[0]) == 32 and received[0] != received[1]
