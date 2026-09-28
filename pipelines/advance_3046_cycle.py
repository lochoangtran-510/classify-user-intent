"""Advance the adopted sequence-3046 Kaggle job, with durable submission intent."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from intent_mlops.inference.batch import sha256_file
from intent_mlops.orchestration.continual_cycle import advance_cycle
from intent_mlops.simulation.continuation import load_lock
from intent_mlops.training.contracts import ContinualTrainingOutputContract
from pipelines.run_kaggle_continual_eval import prepare_job

ROOT = Path(__file__).resolve().parents[1]
TRAINING_REF = 'trnhongxunlc/qwen3-stage2-s3046-20260924'
EVALUATION_REF = 'trnhongxunlc/s3046-v5-paired-eval-20260924'
SNAPSHOT = ROOT / 'runtime/modal/champion5/sessions/20260921T015948-09bc12e4/snapshot'
PARENT = ROOT / 'runtime/kaggle/stage2-backlog-20260919/qwen3_continual_bundle'
LOCK = ROOT / os.getenv('INTENT_CYCLE_LOCK', 'configs/champion_continuation_lock.json')


def cli(args):
    command = [shutil.which('kaggle') or 'kaggle', 'kernels', *args]
    result = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    if result.returncode:
        # Do not persist raw external errors that might include credentials.
        raise RuntimeError('Kaggle command failed; check authentication, quota and job logs')
    return result.stdout


def remote_status(ref):
    try:
        text = cli(['status', ref]).upper()
    except RuntimeError:
        return 'UNAVAILABLE'
    for label in ('COMPLETE', 'RUNNING', 'QUEUED', 'ERROR', 'CANCELLED'):
        if label in text:
            return label
    return 'UNAVAILABLE'


def tick(root: Path, commit):
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'state.json'
    state = json.loads(path.read_text()) if path.exists() else {
        'phase': 'TRAINING', 'training_ref': TRAINING_REF, 'evaluation_ref': EVALUATION_REF,
        'training_version_adopted': 1, 'stream_sequence': 3046,
        'automatic_promotion': False, 'automatic_stream_advance': False,
    }
    if not all(state[k].startswith('trnhongxunlc/') for k in ('training_ref', 'evaluation_ref')):
        raise ValueError('Cycle owner mismatch')
    lock = load_lock(LOCK, ROOT)
    protocol = lock['protocol']
    state.setdefault('snapshot', str(SNAPSHOT))
    state.update(automatic_promotion=True, automatic_stream_advance=True)

    def save(value):
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2))
        temporary.replace(path)
        commit()

    if (state['phase'] == 'COMPLETED'
            and state.get('stop_reason') == 'LOCKED_HORIZON_REACHED'
            and state['stream_sequence'] < protocol['execution']['stop_sequence_limit']):
        from pipelines.extend_stream_protocol import adopt_extension
        state = adopt_extension(root, state, lock)
        save(state)
        return state

    def prepare(value):
        work = root / 'attempts' / uuid4().hex
        training = work / 'training'
        training.mkdir(parents=True)
        cli(['output', value['training_ref'], '-p', str(training)])
        candidate = training / 'qwen3_continual_bundle'
        if not candidate.exists():
            candidate = training
        _, manifest = ContinualTrainingOutputContract().validate(candidate)
        snapshot = Path(value['snapshot'])
        expected = json.loads((snapshot / 'promotion_data_manifest.json').read_text())
        if manifest['model_version'] != expected['candidate_version']:
            raise ValueError('Downloaded training output has a different candidate identity')
        if manifest['training_policy_sha256'] != expected['training_policy_sha256']:
            raise ValueError('Downloaded training output used a different training policy')
        prepared = prepare_job(
            destination=work / 'prepared-evaluation', snapshot=snapshot, candidate=candidate,
            owner='trnhongxunlc', candidate_kernel=value['training_ref'],
            slug=value['evaluation_ref'].split('/')[1], protocol_lock=LOCK,
            parent_bundle=Path(value.get('parent_bundle', PARENT)),
            parent_kernel=value.get('parent_kernel', 'trnhongxunlc/qwen3-stage2-backlog-20260919'),
            detector_bundle=Path(value.get('detector_bundle', ROOT / 'runtime/modal/candidate5')),
            detector_kernel=value.get('detector_kernel', 'trnhongxunlc/stage2-backlog-paired-eval-20260919'),
            active_transition=value.get('active_transition'))
        return {'prepared': str(prepared.relative_to(root)),
                'candidate': str(candidate.relative_to(root)),
                'plan_sha256': sha256_file(prepared / 'evaluation_plan.json'),
                'script_sha256': sha256_file(prepared / 'paired_evaluation.py')}

    def submit(value):
        artifacts = value['evaluation_artifacts']
        prepared = root / artifacts['prepared']
        if (sha256_file(prepared / 'evaluation_plan.json') != artifacts['plan_sha256']
                or sha256_file(prepared / 'paired_evaluation.py') != artifacts['script_sha256']):
            raise ValueError('Prepared evaluation changed before submission')
        cli(['push', '-p', str(prepared), '--accelerator', 'NvidiaTeslaT4'])

    def finish(value):
        work = root / 'decisions' / uuid4().hex
        evaluation = work / 'evaluation'
        evaluation.mkdir(parents=True)
        cli(['output', value['evaluation_ref'], '-p', str(evaluation)])
        prepared = root / value['evaluation_artifacts']['prepared']
        output = work / 'promotion'
        result = subprocess.run([sys.executable, '-m', 'pipelines.evaluate_continual_candidate',
                                 '--evaluation', str(evaluation), '--prepared', str(prepared),
                                 '--output', str(output)], cwd=ROOT, capture_output=True,
                                text=True, timeout=900, check=False)
        if result.returncode:
            raise RuntimeError('Paired evidence validation failed; preserve outputs for inspection')
        decision = json.loads((output / 'decision.json').read_text())
        return {'accepted': decision['accepted'], 'path': str(output.relative_to(root)),
                'sha256': sha256_file(output / 'decision.json')}

    if state['phase'] in {'COMPLETED', 'BUDGET_EXHAUSTED', 'FAILED', 'NEEDS_ATTENTION'}:
        return state
    if state['phase'] in {'DECISION_READY', 'PROMOTING'}:
        from pipelines.automatic_continuation import prepare_resume
        decision_path = root / state['decision']['path'] / 'decision.json'
        if sha256_file(decision_path) != state['decision']['sha256']:
            raise ValueError('Decision checksum changed')
        decision = json.loads(decision_path.read_text())
        manifest = json.loads((Path(state['snapshot']) / 'promotion_data_manifest.json').read_text())
        if decision['comparison_id'] != manifest['comparison_id']:
            raise ValueError('Decision belongs to a different snapshot')
        if decision['accepted'] != state['decision']['accepted']:
            raise ValueError('Decision status mismatch')
        if decision['accepted']:
            from pipelines.automatic_promotion import rollout
            state['phase'] = 'PROMOTING'
            save(state)
            try:
                state = rollout(root, state, protocol, commit)
            except Exception as exc:
                logging.getLogger(__name__).exception('Automatic rollout failed; replay is paused')
                state.update(phase='NEEDS_ATTENTION', reason='ROLLOUT_FAILED',
                             error_type=type(exc).__name__)
                save(state)
                return state
        history = state.setdefault('completed_cycles', [])
        if not any(x['decision_sha256'] == state['decision']['sha256'] for x in history):
            history.append({'sequence': state['stream_sequence'],
                            'accepted': decision['accepted'],
                            'decision_sha256': state['decision']['sha256'],
                            'training_ref': state['training_ref'], 'evaluation_ref': state['evaluation_ref']})
        state.update(prepare_resume(state, protocol))
        save(state)
        return state
    if state['phase'] == 'REPLAYING':
        from pipelines.automatic_continuation import replay_chunk
        state = replay_chunk(root, state, lock, commit)
        save(state)
        return state
    if state['phase'] == 'SNAPSHOT_READY':
        from pipelines.run_kaggle_qwen3_continual import prepare_job as prepare_training
        if state.get('additional_training_jobs', 0) >= protocol.get('execution', {}).get('max_additional_training_jobs', 2):
            state.update(phase='BUDGET_EXHAUSTED', stop_reason='ADDITIONAL_TRAINING_JOB_LIMIT')
            save(state)
            return state
        identity = Path(state['source_session']).name
        state.update(training_ref='trnhongxunlc/qwen3-' + identity,
                     evaluation_ref='trnhongxunlc/paired-' + identity)
        prepared = prepare_training(owner='trnhongxunlc', slug=state['training_ref'].split('/')[1],
            snapshot=Path(state['snapshot']), parent_bundle=Path(state.get('parent_bundle', PARENT)),
            parent_kernel=state.get('parent_kernel', 'trnhongxunlc/qwen3-stage2-backlog-20260919'),
            destination=root / 'training-jobs' / identity)
        state.update(phase='TRAIN_SUBMITTING', additional_training_jobs=state.get('additional_training_jobs', 0) + 1,
                     training_prepared=str(prepared), deployment_accepted=False)
        save(state)
        cli(['push', '-p', str(prepared), '--accelerator', 'NvidiaTeslaT4'])
        state['phase'] = 'TRAINING'
        save(state)
        return state

    return advance_cycle(state, status=remote_status, prepare_evaluation=prepare,
                         submit_evaluation=submit, finish=finish, save=save)
