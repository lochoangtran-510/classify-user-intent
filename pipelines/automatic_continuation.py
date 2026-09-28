"""Resume rejected/promoted cycles in bounded chunks without touching the old prefix."""
from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from uuid import uuid4

from intent_mlops.inference.batch import read_jsonl
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway
from intent_mlops.orchestration.inference_journal import JournaledGateway
from intent_mlops.retraining.online_embeddings import OnlineReviewEncoder
from intent_mlops.simulation.batch_replay import replay_batch
from intent_mlops.simulation.cycle_checkpoint import inspect_checkpoint, seal_checkpoint
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/clinc_cgid_90_20_20_20_v1'
INITIAL_SOURCE = ROOT / 'runtime/modal/champion5/sessions/20260921T015948-09bc12e4'


def freeze_session(source, target):
    target.mkdir(parents=True, exist_ok=False)
    for path in source.rglob('*'):
        if not path.is_file() or path.name.endswith(('-wal', '-shm', '-journal')):
            continue
        dst = target / path.relative_to(source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == '.db':
            old = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
            new = sqlite3.connect(dst)
            try:
                old.backup(new)
                if new.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise ValueError('Invalid continuation database')
            finally:
                old.close()
                new.close()
        else:
            shutil.copyfile(path, dst)


def prepare_resume(value, protocol):
    source = Path(value.get('source_session', INITIAL_SOURCE))
    summary = json.loads((source / 'summary.json').read_text())
    trigger = summary['first_retrain_request']
    if trigger is None:
        raise ValueError('Decision has no matching retrain trigger')
    transition = value.get('active_transition', protocol['champion_transition'])
    checkpoint = seal_checkpoint(source, protocol,
        last_retrain_sequence=trigger['at_sequence'],
        last_failed_payload=(None if value.get('deployment_accepted') else
                             trigger['decision']['retrain_payload_sha256']), transition=transition)
    inspected = inspect_checkpoint(source, checkpoint, DATA / 'stream.jsonl', protocol)
    return {'source_session': str(source), 'resume_checkpoint': checkpoint,
            'stream_sequence': inspected['count'], 'phase': 'REPLAYING',
            'automatic_stream_advance': True}


def replay_chunk(root, value, lock, commit, gateway=None, encoder=None):
    protocol = lock['protocol']
    horizon = protocol['execution']['stop_sequence_limit']
    source = Path(value['source_session'])
    transition = value.get('active_transition', protocol['champion_transition'])
    if value['stream_sequence'] >= horizon:
        return {**value, 'phase': 'COMPLETED', 'stop_reason': 'LOCKED_HORIZON_REACHED'}
    manifest = ROOT / transition['serving_manifest']
    wrapped = JournaledGateway(gateway or ModalPrototypeGateway(manifest,
                               transition.get('modal_app', 'intent-candidate5-inference')),
                               root / 'inference-journal', commit,
                               max_requests=protocol['execution'].get('max_inference_requests', 1200))
    encoder = encoder or OnlineReviewEncoder(ROOT / 'runtime/review-embeddings')
    expected = protocol['review']['encoder']
    for key in ('model', 'model_files_sha256', 'packages'):
        if encoder.metadata[key] != expected[key]:
            raise ValueError(f'Locked review encoder mismatch: {key}')
    selected = protocol['retrain']['selected']
    identity = 'auto-' + uuid4().hex[:16]
    with tempfile.TemporaryDirectory(prefix='intent-replay-') as tmp:
        work = Path(tmp) / identity
        summary = replay_batch(bundle=Path(tmp), stream=DATA / 'stream.jsonl',
            oracle=DATA / 'oracle.jsonl', output=work, draft={}, settings={}, training_policy={},
            live_gateway=wrapped, limit=min(100, horizon - value['stream_sequence']),
            wall_clock=True, continuation=lock, continuation_source=source,
            cycle_checkpoint=value['resume_checkpoint'], window_encoder=encoder)
        if summary['first_retrain_request']:
            decision = summary['first_retrain_request']['decision']
            build_continual_training_snapshot(output_dir=work / 'snapshot',
                champion_schema=json.loads((ROOT / transition['schema']).read_text()),
                parent_model=transition['parent_model'],
                confirmed_new_rows=read_jsonl(work / 'confirmed-new.jsonl'),
                old_training_rows=read_jsonl(ROOT / transition['replay_pool']),
                validation_pool=read_jsonl(DATA / 'validation_pool.jsonl'),
                training_policy=protocol['training'], config=SnapshotConfig(
                    candidate_version='candidate-' + identity,
                    data_version=decision['output']['dataset_version_to_build'],
                    schema_version='schema-' + identity,
                    min_train_samples_per_new_intent=selected['min_train_samples_per_new_intent'],
                    min_total_new_train_samples=selected['min_total_new_train_samples'],
                    replay_per_old_intent=protocol['training']['data']['replay_per_old_intent'],
                    replay_oos_samples=protocol['training']['data']['replay_oos_samples'],
                    min_validation_samples_per_new_intent=protocol['retrain']['data_gate']['min_validation_samples_per_new_intent'],
                    seed=protocol['review']['seed']))
        target = root / 'sessions' / identity
        freeze_session(work, target)
    anchor = value['resume_checkpoint']['checkpoint']
    checkpoint = seal_checkpoint(target, protocol,
        last_retrain_sequence=anchor['last_retrain_sequence'],
        last_failed_payload=anchor['last_failed_payload'], transition=transition)
    inspect_checkpoint(target, checkpoint, DATA / 'stream.jsonl', protocol)
    result = {**value, 'source_session': str(target), 'resume_checkpoint': checkpoint,
              'stream_sequence': summary['events_processed']}
    if summary['inference_error']:
        result.update(phase='NEEDS_ATTENTION', reason=summary['inference_error'])
    elif summary['first_retrain_request']:
        result.update(phase='SNAPSHOT_READY', snapshot=str(target / 'snapshot'))
    elif summary['events_processed'] == horizon:
        result.update(phase='COMPLETED', stop_reason='LOCKED_HORIZON_REACHED')
    return result
