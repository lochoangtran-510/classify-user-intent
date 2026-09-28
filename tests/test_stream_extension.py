import copy
import json
from pathlib import Path

import pytest

from intent_mlops.simulation.continuation import load_lock
from pipelines.extend_stream_protocol import adopt_extension

ROOT = Path(__file__).resolve().parents[1]


def test_extension_preserves_real_4000_prefix_and_pending_cohort(tmp_path):
    audit = ROOT / 'runtime/modal/audit-20260927'
    if not (audit / 'checkpoint/app.db').exists():
        pytest.skip('Audit checkpoint unavailable')
    state = json.loads((audit / 'state.json').read_text())
    state['source_session'] = str(audit / 'checkpoint')
    lock = load_lock(ROOT / 'configs/full_stream_continuation_lock.json', ROOT)
    result = adopt_extension(tmp_path, state, lock)
    assert result['phase'] == 'REPLAYING'
    assert result['stream_sequence'] == 4000
    assert result['resume_checkpoint']['checkpoint']['files'] == state['resume_checkpoint']['checkpoint']['files']
    assert result['resume_checkpoint']['checkpoint']['last_retrain_sequence'] == 3548
    assert result['active_transition'] == state['active_transition']
    assert result['completed_cycles'] == state['completed_cycles']
    changed = copy.deepcopy(lock)
    changed['protocol']['promotion']['limits']['new_f1_floor'] = 0
    with pytest.raises(ValueError, match='changed locked policy'):
        adopt_extension(tmp_path, state, changed)
    state['stream_sequence'] = 3999
    with pytest.raises(ValueError, match='sequence-4000'):
        adopt_extension(tmp_path, state, lock)
