import json

import pytest

from intent_mlops.simulation.batch_replay import replay_batch
from intent_mlops.simulation.cycle_checkpoint import inspect_checkpoint, seal_checkpoint
from tests.test_continuation import encoder, prepare


def test_reject_resume_preserves_prefix_pending_reviews_and_failed_payload(tmp_path):
    bundle, stream, oracle, source, lock, draft, settings, training = prepare(tmp_path)
    trigger = json.loads((source / 'summary.json').read_text())['first_retrain_request']
    checkpoint = seal_checkpoint(source, lock['protocol'], last_retrain_sequence=trigger['at_sequence'],
                                 last_failed_payload=trigger['decision']['retrain_payload_sha256'])
    state = inspect_checkpoint(source, checkpoint, stream, lock['protocol'])
    assert state['count'] == 8 and len(state['pending']) == 1
    output = tmp_path / 'next'
    summary = replay_batch(bundle=bundle, stream=stream, oracle=oracle, output=output,
        draft=draft, settings=settings, training_policy=training, continuation=lock,
        continuation_source=source, cycle_checkpoint=checkpoint, window_encoder=encoder, limit=1)
    assert summary['events_processed'] == 9
    checkpoint2 = seal_checkpoint(output, lock['protocol'], last_retrain_sequence=trigger['at_sequence'],
                                  last_failed_payload=trigger['decision']['retrain_payload_sha256'])
    state2 = inspect_checkpoint(output, checkpoint2, stream, lock['protocol'])
    assert state2['last_failed_payload'] == state['last_failed_payload']
    assert [e.event_id for e in state2['events'][:8]] == [e.event_id for e in state['events']]
    assert state2['resolved'] == state['resolved']
    assert len(state2['pending']) == 1
    (output / 'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        inspect_checkpoint(output, checkpoint2, stream, lock['protocol'])
