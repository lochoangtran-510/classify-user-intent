import json

import pytest

from intent_mlops.inference.batch import sha256_file
from pipelines import advance_3046_cycle as worker


def setup_state(tmp_path, phase):
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    (snapshot / 'promotion_data_manifest.json').write_text('{"comparison_id":"comparison"}')
    promotion = tmp_path / 'promotion'
    promotion.mkdir()
    decision = promotion / 'decision.json'
    decision.write_text('{"accepted":false,"comparison_id":"comparison"}')
    state = {'phase': phase, 'training_ref': 'trnhongxunlc/train',
             'evaluation_ref': 'trnhongxunlc/eval', 'stream_sequence': 3046,
             'snapshot': str(snapshot), 'decision': {'accepted': False,
             'path': 'promotion', 'sha256': sha256_file(decision)}}
    (tmp_path / 'state.json').write_text(json.dumps(state))
    return state


def test_reject_prepares_resume_without_gpu_or_repeated_decision(tmp_path, monkeypatch):
    from pipelines import automatic_continuation
    setup_state(tmp_path, 'DECISION_READY')
    monkeypatch.setattr(worker, 'load_lock', lambda *a: {'protocol': {}})
    monkeypatch.setattr(automatic_continuation, 'prepare_resume',
                        lambda *a: {'phase': 'REPLAYING', 'stream_sequence': 3046})
    monkeypatch.setattr(worker, 'cli', lambda *a: pytest.fail('Reject must not submit a job'))
    commits = []
    result = worker.tick(tmp_path, lambda: commits.append(True))
    assert result['phase'] == 'REPLAYING'
    assert result['stream_sequence'] == 3046
    assert len(result['completed_cycles']) == 1
    assert result['automatic_promotion'] and result['automatic_stream_advance']
    assert len(commits) == 1


def test_training_budget_stops_before_external_submission(tmp_path, monkeypatch):
    state = setup_state(tmp_path, 'SNAPSHOT_READY')
    state['additional_training_jobs'] = 2
    (tmp_path / 'state.json').write_text(json.dumps(state))
    monkeypatch.setattr(worker, 'load_lock', lambda *a: {'protocol': {}})
    monkeypatch.setattr(worker, 'cli', lambda *a: pytest.fail('Budget must stop submission'))
    result = worker.tick(tmp_path, lambda: None)
    assert result['phase'] == 'BUDGET_EXHAUSTED'
    assert worker.tick(tmp_path, lambda: pytest.fail('Terminal state must not write')) == result


def test_tampered_decision_cannot_advance(tmp_path, monkeypatch):
    setup_state(tmp_path, 'DECISION_READY')
    (tmp_path / 'promotion/decision.json').write_text('{"accepted":true}')
    monkeypatch.setattr(worker, 'load_lock', lambda *a: {'protocol': {}})
    with pytest.raises(ValueError, match='checksum'):
        worker.tick(tmp_path, lambda: None)
