"""Adopt an authorized horizon amendment without rewriting past evidence."""
from __future__ import annotations

import json
from pathlib import Path

from intent_mlops.simulation.continuation import load_lock
from intent_mlops.simulation.cycle_checkpoint import inspect_checkpoint, seal_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def adopt_extension(root, state, lock):
    protocol = lock['protocol']
    amendment = protocol['amendment']
    previous = load_lock(ROOT / 'configs/champion_continuation_lock.json', ROOT)
    if amendment['previous_protocol_sha256'] != previous['protocol_sha256']:
        raise ValueError('Extension parent mismatch')
    for key in ('review', 'retrain', 'training', 'promotion', 'candidate_calibration',
                'monitoring_baseline', 'source_sha256', 'champion_transition', 'continuation'):
        if protocol[key] != previous['protocol'][key]:
            raise ValueError(f'Extension changed locked policy: {key}')
    if (state['phase'] != 'COMPLETED' or state['stream_sequence'] != amendment['resume_at_sequence']
            or state.get('stop_reason') != 'LOCKED_HORIZON_REACHED'
            or protocol['execution']['stop_sequence_limit'] != 6000):
        raise ValueError('Extension requires completed sequence-4000 checkpoint')
    source = Path(state['source_session'])
    inspected = inspect_checkpoint(source, state['resume_checkpoint'],
        ROOT / 'data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl', previous['protocol'])
    if inspected['count'] != 4000:
        raise ValueError('Extension checkpoint count mismatch')
    archive = root / 'protocol-amendments' / lock['protocol_sha256']
    archive.mkdir(parents=True, exist_ok=True)
    for name, value in [('previous-state.json', state), ('protocol-lock.json', lock)]:
        path = archive / name
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError('Amendment evidence changed')
        path.write_text(json.dumps(value, indent=2) + '\n')
    anchor = state['resume_checkpoint']['checkpoint']
    checkpoint = seal_checkpoint(source, protocol,
        last_retrain_sequence=anchor['last_retrain_sequence'],
        last_failed_payload=anchor['last_failed_payload'], transition=anchor['transition'])
    inspect_checkpoint(source, checkpoint,
        ROOT / 'data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl', protocol)
    result = {**state, 'phase': 'REPLAYING', 'resume_checkpoint': checkpoint,
              'protocol_sha256': lock['protocol_sha256'],
              'protocol_amendment': str(archive), 'terminal_review_policy':
              protocol['execution']['terminal_review_policy']}
    result.pop('stop_reason', None)
    return result
