"""Explicit, audited retry of one uncommitted inference after coordinator shutdown."""
from __future__ import annotations

import json
from pathlib import Path

from intent_mlops.inference.batch import public_stream, sha256_file
from intent_mlops.simulation.cycle_checkpoint import inspect_checkpoint


def recover(root, lock, project, expected_checkpoint, expected_journal_hash, commit):
    state_path = root / 'state.json'
    state = json.loads(state_path.read_text())
    if (state['phase'] != 'NEEDS_ATTENTION' or state['stream_sequence'] != 5875
            or state.get('reason') != 'Live inference failed; no substitute prediction was saved.'
            or state['resume_checkpoint']['checkpoint_sha256'] != expected_checkpoint):
        raise ValueError('Recovery state differs from inspected failure')
    stream = project / 'data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl'
    inspected = inspect_checkpoint(Path(state['source_session']), state['resume_checkpoint'],
                                   stream, lock['protocol'])
    source = public_stream(stream)[inspected['count']]
    import hashlib
    manifest_hash = state['active_transition']['serving_manifest_sha256']
    key = hashlib.sha256((manifest_hash + source['event_id']).encode()).hexdigest()
    journal = root / 'inference-journal' / (key + '.json')
    if sha256_file(journal) != expected_journal_hash:
        raise ValueError('Failed inference journal changed')
    record = json.loads(journal.read_text())
    if (record['status'] != 'DISPATCHING' or 'prediction' in record
            or record['event_id'] != source['event_id'] or record['text'] != source['text']
            or record['manifest_sha256'] != manifest_hash):
        raise ValueError('Only the verified uncommitted next request may be retried')
    archive = root / 'recoveries' / 'sequence-5876'
    if archive.exists():
        raise ValueError('Recovery already attempted; inspect rather than retry automatically')
    archive.mkdir(parents=True)
    (archive / 'previous-state.json').write_bytes(state_path.read_bytes())
    (archive / 'uncertain-attempt.json').write_bytes(journal.read_bytes())
    (archive / 'recovery.json').write_text(json.dumps({
        'event_id': source['event_id'], 'checkpoint_sha256': expected_checkpoint,
        'journal_sha256': expected_journal_hash, 'request_committed': False,
        'original_remote_outcome': 'unknown', 'retry_policy': 'one_operator_reconciled_attempt',
        'duplicate_gpu_execution_possible': True,
        'reason': 'Complete authorized stream after preserving failed attempt and verifying exact prefix.'
    }, indent=2))
    commit()  # Preserve the uncertain attempt before allowing any replacement dispatch.
    journal.unlink()
    result = {**state, 'phase': 'REPLAYING', 'inference_recovery': str(archive)}
    result.pop('reason', None)
    temporary = state_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(state_path)
    commit()
    return {'phase': result['phase'], 'stream_sequence': result['stream_sequence'],
            'retry_event_id': source['event_id'], 'archive': str(archive)}
