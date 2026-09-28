import copy

import pytest

from intent_mlops.orchestration.continual_cycle import advance_cycle


def test_lost_submit_response_is_reconciled_without_second_gpu_job():
    durable = {'phase': 'TRAINING', 'training_ref': 'train', 'evaluation_ref': 'eval'}
    submissions = []

    def save(state):
        durable.clear()
        durable.update(copy.deepcopy(state))

    def submit(state):
        assert durable['phase'] == 'EVAL_SUBMITTING'
        submissions.append(state['evaluation_ref'])
        raise TimeoutError('Response lost after remote submit')

    kwargs = {'status': lambda _: 'COMPLETE', 'prepare_evaluation': lambda _: {'plan': 'sha'},
              'submit_evaluation': submit, 'finish': lambda _: {'accepted': False}, 'save': save}
    with pytest.raises(TimeoutError):
        advance_cycle(dict(durable), **kwargs)
    assert durable['phase'] == 'EVAL_SUBMITTING'
    kwargs['status'] = lambda _: 'RUNNING'
    advance_cycle(dict(durable), **kwargs)
    assert durable['phase'] == 'EVALUATING' and submissions == ['eval']
    kwargs['status'] = lambda _: 'COMPLETE'
    advance_cycle(dict(durable), **kwargs)
    assert durable['phase'] == 'DECISION_READY'
    assert durable['decision'] == {'accepted': False}
    assert submissions == ['eval']
    advance_cycle(dict(durable), **kwargs)
    assert submissions == ['eval']


def test_unknown_submission_needs_attention_instead_of_retry():
    state = {'phase': 'EVAL_SUBMITTING', 'training_ref': 'train', 'evaluation_ref': 'eval'}

    def forbidden(*args):
        raise AssertionError('Must not dispatch GPU jobs')

    result = advance_cycle(state, status=lambda _: 'UNAVAILABLE', prepare_evaluation=forbidden,
                           submit_evaluation=forbidden, finish=forbidden, save=lambda _: None)
    assert result['phase'] == 'NEEDS_ATTENTION'


def test_failed_training_does_not_submit_evaluation():
    state = {'phase': 'TRAINING', 'training_ref': 'train', 'evaluation_ref': 'eval'}

    def forbidden(*args):
        raise AssertionError('Must not dispatch GPU jobs')

    result = advance_cycle(state, status=lambda _: 'ERROR', prepare_evaluation=forbidden,
                           submit_evaluation=forbidden, finish=forbidden, save=lambda _: None)
    assert result['phase'] == 'FAILED'


def test_remote_deployment_import_does_not_read_local_protocol(monkeypatch):
    import runpy
    from pathlib import Path

    import modal

    monkeypatch.setattr(modal, 'is_local', lambda: False)
    original = Path.read_text

    def read(path, *args, **kwargs):
        if path.name == 'champion_continuation_lock.json':
            raise AssertionError('Remote module import must not build local mounts')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', read)
    runpy.run_path(str(Path(__file__).parents[1] / 'deploy/modal_cycle3046.py'))
