from types import SimpleNamespace

import pytest

from intent_mlops.domain import PredictionResult
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.orchestration.inference_journal import JournaledGateway


def test_committed_inference_is_reused_after_worker_restart(tmp_path):
    calls = []
    def predict(text):
        calls.append(text)
        return PredictionResult('domain', 'label', .9, {}, 'v1', 's1', 1, detector_score=.1)
    gateway = SimpleNamespace(manifest={}, manifest_sha256='hash', predict=predict)
    source = {'event_id': '1', 'text': 'hello'}
    first = JournaledGateway(gateway, tmp_path, lambda: None).predict_event(source)
    second = JournaledGateway(gateway, tmp_path, lambda: None).predict_event(source)
    assert first == second and calls == ['hello']


def test_uncertain_inference_is_not_reissued_and_budget_is_enforced(tmp_path):
    calls = []
    def predict(text):
        calls.append(text)
        raise RemoteInferenceError('Network lost')
    gateway = SimpleNamespace(manifest={}, manifest_sha256='hash', predict=predict)
    journal = JournaledGateway(gateway, tmp_path, lambda: None, max_requests=1)
    with pytest.raises(RemoteInferenceError):
        journal.predict_event({'event_id': '1', 'text': 'hello'})
    with pytest.raises(RemoteInferenceError, match='uncertain'):
        journal.predict_event({'event_id': '1', 'text': 'hello'})
    with pytest.raises(RemoteInferenceError, match='budget'):
        journal.predict_event({'event_id': '2', 'text': 'next'})
    assert calls == ['hello']
