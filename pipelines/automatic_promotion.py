"""Candidate isolation, fixed serving checks, atomic route activation and rollback."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import modal
import pandas as pd

from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway
from intent_mlops.inference.qwen_runtime import verify_bundle
from intent_mlops.orchestration.inference_journal import JournaledGateway

ROOT = Path(__file__).resolve().parents[1]


def rollout(root, value, protocol, commit):
    decision_path = root / value['decision']['path'] / 'decision.json'
    if sha256_file(decision_path) != value['decision']['sha256']:
        raise ValueError('Promotion decision changed')
    decision = json.loads(decision_path.read_text())
    if not decision['accepted'] or not all(g['accepted'] for g in decision['gates'].values()):
        raise ValueError('Cannot deploy a rejected candidate')
    candidate = root / value['evaluation_artifacts']['candidate']
    snapshot = Path(value['snapshot'])
    previous = value.get('active_transition', protocol['champion_transition'])
    training = json.loads((candidate / 'training_manifest.json').read_text())
    bundle = root / 'serving' / training['model_version']
    bundle.mkdir(parents=True, exist_ok=True)
    shutil.copytree(candidate / 'adapter', bundle / 'adapter', dirs_exist_ok=True)
    shutil.copyfile(candidate / 'label_schema.json', bundle / 'label_schema.json')
    for name in ('prototype_detector.safetensors', 'prototype_labels.json', 'threshold.json'):
        shutil.copyfile(root / value['decision']['path'] / 'detector' / name, bundle / name)
    schema = json.loads((bundle / 'label_schema.json').read_text())
    manifest = {'model_version': training['model_version'], 'schema_version': schema['schema_version'],
        'base_model': training['base_model'], 'base_model_revision': training['base_model_resolved_revision'],
        'max_length': 256, 'threshold': json.loads((bundle / 'threshold.json').read_text())['threshold'],
        'detector_name': 'prototype_cosine_distance', 'confidence_kind': 'known_scope_probability',
        'intent_to_domain': {r['name']: r['domain'] for r in schema['intents']},
        'source_decision_sha256': value['decision']['sha256'],
        'training_metrics': json.loads((candidate / 'metrics.json').read_text()),
        'artifact_sha256': {str(p.relative_to(bundle)): sha256_file(p)
                           for p in sorted(bundle.rglob('*')) if p.is_file()
                           and p.name != 'serving_manifest.json'}}
    manifest_path = bundle / 'serving_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    verify_bundle(bundle)
    app_name = 'intent-auto-' + value['decision']['sha256'][:16]
    module = root / 'serving' / (app_name + '.py')
    # Derive only the deployment name and local bundle location from the tested template.
    template = (ROOT / 'deploy/modal_candidate5.py').read_text()
    template = template.replace('modal.App("intent-candidate5-inference")', f'modal.App({app_name!r})')
    template = template.replace('ROOT / "runtime/modal/candidate5"', f'Path({str(bundle)!r})')
    module.write_text(template)
    commit()
    subprocess.run([sys.executable, '-m', 'modal', 'deploy', str(module), '--env', 'main'],
                   check=True, timeout=900, env={**os.environ, 'MODAL_AUTOMOUNT': '1'})
    new_gateway = JournaledGateway(ModalPrototypeGateway(manifest_path, app_name),
                                   root / 'inference-journal', commit,
                                   max_requests=protocol['execution'].get('max_inference_requests', 1200))
    old_gateway = JournaledGateway(ModalPrototypeGateway(ROOT / previous['serving_manifest'],
                                  previous.get('modal_app', 'intent-candidate5-inference')),
                                  root / 'inference-journal', commit,
                                  max_requests=protocol['execution'].get('max_inference_requests', 1200))
    validation = read_jsonl(ROOT / 'data/processed/clinc_cgid_90_20_20_20_v1/validation_pool.jsonl')
    old, new = set(old_gateway.manifest['intent_to_domain']), set(manifest['intent_to_domain'])
    rows = ([r for r in validation if r['label'] in old][:40]
            + [r for r in validation if r['label'] in new - old][:5]
            + [r for r in validation if r['label'] == 'oos'][:5])
    evaluation = (root / value['decision']['path']).parent / 'evaluation/candidate_evaluation'
    reference = pd.read_parquet(evaluation / 'validation_predictions.parquet').set_index('source_sample_id')
    results = []
    for row in rows:
        source = {'event_id': 'serve-' + value['decision']['sha256'] + '-' + row['sample_id'],
                  'text': row['text']}
        a, b = old_gateway.predict_event(source), new_gateway.predict_event(source)
        ref = reference.loc[row['sample_id']]
        if b.predicted_intent != ref['known_label'] or abs(b.detector_score - float(ref['prototype_distance'])) >= .005:
            raise ValueError('Candidate serving parity failed; champion unchanged')
        results.append((a, b))
    warm = [(a, b) for a, b in results if a.cold_start is False and b.cold_start is False]
    if len(warm) < 40:
        raise ValueError('Insufficient warm serving pairs')
    p95 = [sorted(pair[i].latency_ms for pair in warm)[math.ceil(.95 * len(warm)) - 1] for i in (0, 1)]
    if p95[1] / p95[0] > protocol['promotion']['limits']['p95_latency_ratio']:
        raise ValueError('Serving latency gate failed')
    pool_path = bundle.parent / (app_name + '-replay-pool.jsonl')
    pool = read_jsonl(ROOT / previous['replay_pool']) + read_jsonl(snapshot / 'train.jsonl')
    ids = [r.get('sample_id', r.get('source_sample_id')) for r in pool]
    if len(set(ids)) != len(ids):
        # Do not silently change provenance by keeping one conflicting row.
        raise ValueError('Promotion replay pool has duplicate IDs')
    pool_path.write_text(''.join(json.dumps(r) + '\n' for r in pool))
    commit()
    activate = modal.Function.from_name('intent-thesis-demo', 'activate_champion', environment_name='main')
    args = (manifest, app_name, previous['model_version'], decision_path.read_text())
    activation = activate_and_verify(activate.remote,
        modal.Function.from_name('intent-thesis-demo', 'transaction', environment_name='main').remote,
        args, manifest['model_version'])
    transition = {'model_version': manifest['model_version'], 'previous_model': previous['model_version'],
        'registry_version': activation.get('registry_version', manifest['model_version']),
        'promoted_at': datetime.now(UTC).isoformat(), 'bundle': str(bundle),
        'serving_manifest': str(manifest_path), 'serving_manifest_sha256': sha256_file(manifest_path),
        'schema': str(bundle / 'label_schema.json'), 'replay_pool': str(pool_path), 'modal_app': app_name,
        'parent_model': {'model_version': manifest['model_version'],
                        'adapter_model_sha256': manifest['artifact_sha256']['adapter/adapter_model.safetensors']}}
    return {**value, 'active_transition': transition, 'parent_bundle': str(candidate),
            'parent_kernel': value['training_ref'], 'detector_bundle': str(bundle),
            'detector_kernel': value['evaluation_ref'], 'deployment_accepted': True}


def activate_and_verify(activate, transaction, args, model_version):
    """Rollback a cutover on a failed/mismatched health response, including lost replies."""
    try:
        activation = activate(*args)
        health = transaction('GET', '/health', '', b'', None)
        if health['status'] != 200 or json.loads(health['body'])['model_version'] != model_version:
            raise ValueError('Post-activation health mismatch')
        return activation
    except Exception:
        activate(*args, rollback=True)
        raise
