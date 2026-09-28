import pytest

from pipelines.automatic_promotion import activate_and_verify


@pytest.mark.parametrize('failure', ['wrong_model', 'unavailable', 'lost_activation_reply'])
def test_post_cutover_failure_attempts_rollback(failure):
    calls = []

    def activate(*args, rollback=False):
        calls.append(rollback)
        if failure == 'lost_activation_reply' and not rollback:
            raise TimeoutError('Response lost after route was committed')
        return {'status': 'ACTIVE'}

    def transaction(*args):
        if failure == 'unavailable':
            raise TimeoutError('Health unavailable')
        return {'status': 200, 'body': b'{"model_version":"old"}'}

    with pytest.raises((ValueError, TimeoutError)):
        activate_and_verify(activate, transaction, (), 'new')
    assert calls == [False, True]


def test_successful_cutover_does_not_rollback():
    calls = []

    def activate(*args, rollback=False):
        calls.append(rollback)
        return {'status': 'ACTIVE', 'registry_version': '6'}

    result = activate_and_verify(activate,
        lambda *a: {'status': 200, 'body': b'{"model_version":"new"}'}, (), 'new')
    assert result['registry_version'] == '6'
    assert calls == [False]
