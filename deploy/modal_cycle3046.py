"""Bounded continual learning coordinator with durable decisions and automatic shutdown."""
import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App('intent-cycle3046')
volume = modal.Volume.from_name('intent-cycle3046-state', create_if_missing=True)
mutex = modal.Dict.from_name('intent-cycle3046-writer', create_if_missing=True)
secret = modal.Secret.from_name('intent-cycle3046-kaggle', required_keys=['KAGGLE_CREDENTIALS_JSON'])
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('modal==1.5.5', 'kaggle==2.2.4', 'PyYAML==6.0.3', 'pandas==2.3.3', 'pyarrow==25.0.1',
                      'httpx==0.28.1', 'pydantic==2.13.4', 'fastembed==0.7.4',
                      'onnxruntime==1.30.0', 'numpy==2.5.2', 'scikit-learn==1.9.0')
         .env({'PYTHONPATH': '/opt/cycle/src:/opt/cycle',
               'INTENT_CYCLE_LOCK': os.getenv('INTENT_CYCLE_LOCK', 'configs/champion_continuation_lock.json')}))
directories = ['src', 'pipelines', 'kaggle', 'configs', 'deploy',
               'data/processed/clinc_cgid_90_20_20_20_v1',
               'runtime/kaggle/stage2-backlog-20260919/qwen3_continual_bundle',
               'runtime/modal/candidate5',
               'runtime/modal/champion5/sessions/20260921T015948-09bc12e4',
               'runtime/review-embeddings/model-cache']
if modal.is_local():
    image = image.add_local_file(ROOT / 'runtime/review-embeddings/manifest.json',
                                '/opt/cycle/runtime/review-embeddings/manifest.json')
    for name in directories:
        image = image.add_local_dir(ROOT / name, '/opt/cycle/' + name,
                                    ignore=['**/__pycache__/**', '**/*.pyc'])
    lock = json.loads((ROOT / 'configs/champion_continuation_lock.json').read_text())
    for name in lock['protocol']['source_sha256']:
        if not any(Path(name).is_relative_to(directory) for directory in directories):
            image = image.add_local_file(ROOT / name, '/opt/cycle/' + name)



@app.function(image=image, secrets=[secret], volumes={'/cycle-state': volume},
              cpu=0.5, memory=2048, min_containers=0, max_containers=1,
              scaledown_window=15, timeout=1800, retries=0,
              schedule=modal.Period(minutes=30) if os.getenv('INTENT_CYCLE_SCHEDULE') == '1' else None)
def advance():
    from uuid import uuid4

    from pipelines.advance_3046_cycle import tick

    if not mutex.put('writer', uuid4().hex, skip_if_exists=True):
        return {'phase': 'BUSY_OR_RECOVERY_REQUIRED'}
    release = True

    def commit():
        nonlocal release
        release = False
        volume.commit()
        release = True

    try:
        volume.reload()
        # Kaggle 2.x OAuth reads ~/.kaggle/credentials.json, independently of
        # KAGGLE_CONFIG_DIR (which only controls the legacy API-key config).
        path = Path.home() / '.kaggle/credentials.json'
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            path.write_text(os.environ['KAGGLE_CREDENTIALS_JSON'])
            path.chmod(0o600)
            try:
                result = tick(Path('/cycle-state'), commit)
            except Exception as exc:
                import logging

                logging.getLogger(__name__).exception('Cycle paused after an unexpected error')
                if not release:
                    raise  # An uncertain commit must retain the writer lock.
                state_path = Path('/cycle-state/state.json')
                result = json.loads(state_path.read_text()) if state_path.exists() else {}
                # Submission intent is reconciled by the next tick, never dispatched twice.
                if result.get('phase') not in {'TRAIN_SUBMITTING', 'EVAL_SUBMITTING'}:
                    result.update(previous_phase=result.get('phase'), phase='NEEDS_ATTENTION',
                                  reason='WORKER_ERROR', error_type=type(exc).__name__)
                    temporary = state_path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(result, indent=2))
                    temporary.replace(state_path)
                    commit()
            print({'phase': result['phase'], 'training_ref': result.get('training_ref'),
                   'evaluation_ref': result.get('evaluation_ref'), 'decision': result.get('decision')})
        finally:
            path.unlink(missing_ok=True)
    finally:
        if release:
            mutex.pop('writer', None)
    if result['phase'] in {'COMPLETED', 'BUDGET_EXHAUSTED', 'FAILED', 'NEEDS_ATTENTION'}:
        import subprocess
        import sys

        # State is committed and the writer lock released before stopping this app.
        # Stopping removes its schedule; the demo and GPU apps are separate.
        subprocess.run([sys.executable, '-m', 'modal', 'app', 'stop',
                        'intent-cycle3046', '--env', 'main', '--yes'], check=True, timeout=60)
    return result


@app.function(image=image, volumes={'/cycle-state': volume}, timeout=180, retries=0)
def recover_inference(expected_checkpoint: str, expected_journal_hash: str):
    from uuid import uuid4

    from intent_mlops.simulation.continuation import load_lock
    from pipelines.recover_stream_inference import recover

    if not mutex.put('writer', uuid4().hex, skip_if_exists=True):
        raise ValueError('A writer is active or requires recovery')
    release = True

    def commit():
        nonlocal release
        release = False
        volume.commit()
        release = True

    try:
        volume.reload()
        project = Path('/opt/cycle')
        lock = load_lock(project / os.environ['INTENT_CYCLE_LOCK'], project)
        return recover(Path('/cycle-state'), lock, project, expected_checkpoint,
                       expected_journal_hash, commit)
    finally:
        if release:
            mutex.pop('writer', None)
