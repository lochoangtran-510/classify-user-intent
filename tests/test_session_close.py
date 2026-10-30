import json
from pathlib import Path

import pytest

from pipelines import luma_session_close
from pipelines.luma_cloud_acceptance import new_root


@pytest.mark.parametrize('failure', ['active_dag', 'backup_failed', 'changed_after_drain', 'restore_failed'])
def test_incomplete_checkpoint_never_claims_clean_shutdown(tmp_path, monkeypatch, failure):
    app = tmp_path / 'app'
    app.mkdir()
    calls = []

    class Snapshot:
        def __init__(self, *args):
            pass

        def sql(self, sql):
            return '1' if failure == 'active_dag' else '0'

        def backup(self, destination):
            if failure == 'backup_failed':
                raise RuntimeError('injected backup failure')
            snapshot = destination / 'snapshot'
            snapshot.mkdir(parents=True)
            (snapshot / 'manifest.json').write_text(json.dumps({'sqlite': {'frozen': True}}))
            return {'status': 'backed_up'}

        def restore(self, *args):
            raise RuntimeError('injected restore failure')

        def cmd(self, *args):
            calls.append(args)

    monkeypatch.setattr(luma_session_close, 'Snapshot', Snapshot)
    monkeypatch.setattr(luma_session_close, 'inventory', lambda path: {'frozen': failure != 'changed_after_drain'})
    monkeypatch.setattr(luma_session_close.subprocess, 'run', lambda argv, **kw: calls.append(argv))
    with pytest.raises((ValueError, RuntimeError)):
        luma_session_close.close(app, app / 'background', poweroff=True)
    report = json.loads((app / 'last-session-close.json').read_text())
    assert report['status'] == 'unclean_backup_or_drain_failed'
    assert not any('poweroff' in call for call in calls)
    assert 'backup' not in report


def test_fault_drill_refuses_production_or_reused_destination(tmp_path):
    for path in (Path('/srv/luma'), tmp_path, Path('/var/tmp/other-root')):
        with pytest.raises(ValueError):
            new_root(path)
