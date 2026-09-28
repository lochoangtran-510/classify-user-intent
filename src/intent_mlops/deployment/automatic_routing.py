"""Atomic routing changes within the caller's serialized durable transaction."""
from __future__ import annotations

import json
from datetime import UTC, datetime


def switch_route(state, *, manifest, app_name, expected_parent, decision, fallback, rollback=False):
    current_path = state / 'serving.json'
    current = json.loads(current_path.read_text()) if current_path.exists() else fallback
    key = manifest['model_version']
    history_path = state / 'routing-history' / (manifest['source_decision_sha256'] + '.json')
    registry_path = state / 'registry.json'
    pointer = state / 'deployment/current.json'
    registry = json.loads(registry_path.read_text())
    if rollback:
        if current['manifest']['model_version'] == expected_parent:
            return {'status': 'ROLLED_BACK', 'model_version': expected_parent}
        history = json.loads(history_path.read_text())
        if current['manifest']['model_version'] != key:
            raise ValueError('Cannot roll back an unrelated model')
        current_path.write_text(json.dumps(history['route']))
        pointer.write_text(json.dumps(history['pointer']))
        old = history['alias']
        for version in registry['versions']:
            version['status'] = 'champion' if version['version'] == old else 'archived'
        registry['aliases']['champion'] = old
        registry_path.write_text(json.dumps(registry))
        return {'status': 'ROLLED_BACK', 'model_version': expected_parent}
    if current['manifest']['model_version'] == key:
        return {'status': 'ACTIVE', 'model_version': key}
    if (not decision['accepted'] or set(decision.get('gates', {})) != {'G1_data', 'G2_old', 'G3_new', 'G4_ood', 'G5_serving'}
            or not all(g['accepted'] for g in decision['gates'].values())):
        raise ValueError('Promotion requires every gate to pass')
    if current['manifest']['model_version'] != expected_parent:
        raise ValueError('Serving parent changed since evaluation')
    history_path.parent.mkdir(parents=True, exist_ok=True)
    if not history_path.exists():
        history_path.write_text(json.dumps({'route': current, 'pointer': json.loads(pointer.read_text()),
                                            'alias': registry['aliases']['champion']}))
    version = str(registry['next_version'])
    registry['next_version'] += 1
    for item in registry['versions']:
        item['status'] = 'archived'
    estimates = decision['estimates']
    record = {'version': version, 'run_id': key, 'artifact_uri': 'modal://' + app_name,
              'status': 'champion', 'metrics': {
                  'macro_f1': estimates['combined']['candidate_macro_f1'],
                  'old_intent_f1': estimates['old']['candidate_macro_f1'],
                  'new_intent_f1': estimates['new']['candidate_macro_f1']['point'],
                  'harmonic_f1': manifest['training_metrics']['harmonic_f1'],
                  'ood_auroc': estimates['ood']['candidate_auroc'],
                  'ood_fpr95': estimates['ood']['candidate_fpr95'],
                  'forgetting': max(0, -estimates['old']['delta_macro_f1']['point']),
                  'training_time_sec': manifest['training_metrics']['training_time_sec']},
              'metadata': {'source_model_version': key, 'schema_version': manifest['schema_version'],
                           'source_registry': 'Automated online registry; MLflow remains local',
                           'evaluation_status': 'accepted', 'demo_isolated': True}}
    registry['versions'].append(record)
    registry['aliases']['champion'] = version
    registry_path.write_text(json.dumps(registry))
    old_pointer = json.loads(pointer.read_text())
    pointer.write_text(json.dumps({'model_version': version, 'run_id': key,
        'schema_version': manifest['schema_version'], 'artifact_uri': record['artifact_uri'],
        'deployed_at': datetime.now(UTC).isoformat(), 'previous': old_pointer, 'demo_isolated': True}))
    current_path.write_text(json.dumps({'manifest': manifest, 'modal_app': app_name}))
    return {'status': 'ACTIVE', 'model_version': key, 'registry_version': version}
