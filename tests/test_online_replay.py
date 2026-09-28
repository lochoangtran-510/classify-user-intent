import httpx
import pytest

from pipelines.check_online_replay import prepare_plan, request


def test_plan_is_bounded_stable_and_separate_from_thesis_stream(tmp_path):
    plan = prepare_plan(tmp_path)
    assert plan == prepare_plan(tmp_path)
    assert len(plan['rows']) == 250
    assert sum(row['origin'] == 'synthetic_ood_probe' for row in plan['rows']) == 50
    assert all(row['origin'] in {'stage0_training', 'synthetic_ood_probe'}
               for row in plan['rows'])


def test_retry_preserves_body_and_idempotency_key(monkeypatch):
    monkeypatch.setattr('pipelines.check_online_replay.time.sleep', lambda _: None)
    received = []

    def serve(req):
        received.append((req.headers['Idempotency-Key'], req.content))
        if len(received) == 1:
            raise httpx.ReadTimeout('Response lost after server commit')
        return httpx.Response(200, json={'event_id': 'same-event'})

    with httpx.Client(transport=httpx.MockTransport(serve), base_url='https://test') as client:
        assert request(client, 'POST', '/predict', {'text': 'hello'}, 'stable-key') == {
            'event_id': 'same-event'}
    assert len(received) == 2 and received[0] == received[1]


def test_permanent_failure_is_not_retried():
    received = []

    def serve(req):
        received.append(req)
        return httpx.Response(401)

    with (httpx.Client(transport=httpx.MockTransport(serve), base_url='https://test') as client,
          pytest.raises(httpx.HTTPStatusError)):
        request(client, 'GET', '/health')
    assert len(received) == 1
