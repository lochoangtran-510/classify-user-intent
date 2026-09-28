import json

import pytest

from intent_mlops.deployment.automatic_routing import switch_route


def test_activation_is_idempotent_and_rollback_preserves_user_data(tmp_path):
    (tmp_path / 'deployment').mkdir()
    (tmp_path / 'app.db').write_bytes(b'user-data-must-survive')
    (tmp_path / 'registry.json').write_text(json.dumps({'next_version': 6,
        'aliases': {'champion': '5'}, 'versions': [{'version': '5', 'status': 'champion'}]}))
    (tmp_path / 'deployment/current.json').write_text('{"model_version":"5"}')
    manifest = {'model_version': 'v6', 'schema_version': 's6', 'source_decision_sha256': 'abc',
                'training_metrics': {'harmonic_f1': .9, 'training_time_sec': 1}}
    decision = {'accepted': True, 'gates': {g: {'accepted': True} for g in ('G1_data', 'G2_old', 'G3_new', 'G4_ood', 'G5_serving')}, 'estimates': {
        'combined': {'candidate_macro_f1': .9},
        'old': {'candidate_macro_f1': .9, 'delta_macro_f1': {'point': 0}},
        'new': {'candidate_macro_f1': {'point': .9}},
        'ood': {'candidate_auroc': .9, 'candidate_fpr95': .1}}}
    args = {'manifest': manifest, 'app_name': 'candidate', 'expected_parent': 'v5', 'decision': decision,
            'fallback': {'manifest': {'model_version': 'v5'}, 'modal_app': 'old'}}
    assert switch_route(tmp_path, **args)['status'] == 'ACTIVE'
    assert switch_route(tmp_path, **args)['status'] == 'ACTIVE'
    registry = json.loads((tmp_path / 'registry.json').read_text())
    assert len(registry['versions']) == 2
    assert switch_route(tmp_path, **args, rollback=True)['status'] == 'ROLLED_BACK'
    assert switch_route(tmp_path, **args, rollback=True)['status'] == 'ROLLED_BACK'
    assert json.loads((tmp_path / 'registry.json').read_text())['aliases']['champion'] == '5'
    assert (tmp_path / 'app.db').read_bytes() == b'user-data-must-survive'
    decision['accepted'] = False
    with pytest.raises(ValueError, match='every gate'):
        switch_route(tmp_path, **args)
