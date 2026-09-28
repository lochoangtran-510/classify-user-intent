import json
from pathlib import Path

import pytest

from intent_mlops.inference.batch import sha256_file
from pipelines import recover_stream_inference as recovery


def fixture(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    source = recovery.public_stream(root / 'data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl')[5875]
    manifest = '7a979b7af412c5145d82a3605571b576a9a89554495815872da9b290bba5f775'
    state = {'phase': 'NEEDS_ATTENTION', 'stream_sequence': 5875,
             'reason': 'Live inference failed; no substitute prediction was saved.',
             'source_session': str(tmp_path),
             'resume_checkpoint': {'checkpoint_sha256': 'fixture-checkpoint'},
             'active_transition': {'serving_manifest_sha256': manifest}}
    record = {'status': 'DISPATCHING', 'event_id': source['event_id'],
              'text': source['text'], 'manifest_sha256': manifest}
    dest = tmp_path / 'inference-journal' / 'f14ee27e59b99a87f3cf1eb3e61920a029ecfa428039733ece79eaaf146bebce.json'
    dest.parent.mkdir()
    dest.write_text(json.dumps(record))
    (tmp_path / 'state.json').write_text(json.dumps(state))
    monkeypatch.setattr(recovery, 'inspect_checkpoint', lambda *a: {'count': 5875})
    return root, state['resume_checkpoint']['checkpoint_sha256'], dest


def test_recovery_archives_uncertainty_and_never_retries_twice(tmp_path, monkeypatch):
    project, checkpoint, journal = fixture(tmp_path, monkeypatch)
    before = (tmp_path / 'state.json').read_bytes()
    original = journal.read_bytes()
    commits = []
    result = recovery.recover(tmp_path, {'protocol': {}}, project, checkpoint,
                              sha256_file(journal), lambda: commits.append(True))
    assert result['retry_event_id'] == 'evt_005876'
    assert (tmp_path / 'recoveries/sequence-5876/previous-state.json').read_bytes() == before
    assert (tmp_path / 'recoveries/sequence-5876/uncertain-attempt.json').read_bytes() == original
    assert not journal.exists() and len(commits) == 2
    with pytest.raises(ValueError, match='state differs'):
        recovery.recover(tmp_path, {'protocol': {}}, project, checkpoint, 'bad', lambda: None)


def test_changed_journal_cannot_be_retried(tmp_path, monkeypatch):
    project, checkpoint, journal = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='journal changed'):
        recovery.recover(tmp_path, {'protocol': {}}, project, checkpoint, 'bad', lambda: None)
    assert journal.exists()
    assert not (tmp_path / 'recoveries').exists()
