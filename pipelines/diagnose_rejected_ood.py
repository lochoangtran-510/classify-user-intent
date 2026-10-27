"""Read-only development diagnosis of the five rejected live candidates."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runtime/modal/full-stream-20260928'


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def analyze():
    summary = read(BASE / 'verified-summary.json')
    sources = [(1800, ROOT / 'runtime/promotion/cluster20-development')]
    sources += [(c['sequence'], (BASE / c['decision_file']).parent)
                for c in summary['cycles_since_3046'] if not c['accepted']]
    labels = {r['sample_id']: r['label'] for r in rows(
        ROOT / 'data/processed/clinc_cgid_90_20_20_20_v1/test_pool.jsonl')}
    result = {'evaluation_mode': 'development_diagnostic_only', 'cycles': []}
    for sequence, directory in sources:
        decision = read(directory / 'decision.json')
        plan = read(directory / 'evaluation_plan.json')
        manifest = plan['snapshot_manifest']
        evidence = directory / 'evidence/ood_predictions.jsonl'
        records = rows(evidence)
        assert len({r['sample_id'] for r in records}) == len(records)
        y = np.array([r['is_ood'] for r in records], dtype=bool)
        lab = np.array([labels[r['sample_id']] for r in records])
        known = ~y
        masks = {'supported': known, 'true_oos': lab == 'oos',
                 'unsupported': y & (lab != 'oos')}
        assert sum(m.sum() for m in masks.values()) == len(y)
        entry = {'sequence': sequence, 'source': str(directory.relative_to(ROOT)),
                 'evidence_sha256': hashlib.sha256(evidence.read_bytes()).hexdigest(),
                 'new_train_counts': manifest['new_intent_train_counts'],
                 'replay_sample_count': manifest['replay_sample_count'],
                 'original_estimates': decision['estimates'], 'models': {}}
        scores = {}
        for role in ['champion', 'candidate']:
            s = np.array([r[role + '_score'] for r in records])
            p = np.array([r[role + '_is_ood'] for r in records], dtype=bool)
            assert np.isfinite(s).all()
            assert abs(f1_score(y, p) - decision['estimates']['ood'][role + '_f1']) < 1e-12
            scores[role] = s
            model = {'auroc': roc_auc_score(y, s), 'slices': {}, 'per_intent': {}}
            # An interval is evidence about a threshold, not its exact logged value.
            model['threshold_consistent_interval'] = [float(s[~p].max()), float(s[p].min())]
            exact = directory / f'gpu_evaluation/{role}/threshold.json'
            model['logged_threshold'] = read(exact)['threshold'] if exact.exists() else None
            for name, mask in masks.items():
                model['slices'][name] = {'n': int(mask.sum()),
                    'errors': int((p[mask] != y[mask]).sum()),
                    'score_quantiles_10_50_90': np.quantile(s[mask], [.1, .5, .9]).tolist()}
                if name != 'supported':
                    sub = mask | known
                    fpr, tpr, _ = roc_curve(y[sub], s[sub])
                    model['slices'][name]['auroc_vs_supported'] = roc_auc_score(y[sub], s[sub])
                    model['slices'][name]['oracle_recall_at_empirical_fpr_le_3pct'] = float(tpr[fpr <= .03].max())
            for intent in sorted(set(lab)):
                mask = lab == intent
                model['per_intent'][intent] = {'n': int(mask.sum()),
                    'errors': int((p[mask] != y[mask]).sum()),
                    'ood': bool(y[mask][0])}
            entry['models'][role] = model
        # Paired, class-stratified bootstrap: diagnostic uncertainty, not a promotion gate.
        rng = np.random.default_rng(20261007)
        pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
        deltas = []
        for _ in range(1000):
            idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            deltas.append(roc_auc_score(y[idx], scores['candidate'][idx]) -
                          roc_auc_score(y[idx], scores['champion'][idx]))
        entry['paired_auroc_delta_ci95'] = np.quantile(deltas, [.025, .975]).tolist()
        result['cycles'].append(entry)
    assert [c['sequence'] for c in result['cycles']] == [1800, 3046, 4295, 4798, 5541]
    return result


if __name__ == '__main__':
    output = ROOT / 'outputs/reject-ood-diagnosis'
    output.mkdir(parents=True, exist_ok=True)
    result = analyze()
    (output / 'diagnosis.json').write_text(json.dumps(result, indent=2) + '\n')
    for c in result['cycles']:
        print(c['sequence'], 'train', sum(c['new_train_counts'].values()), 'replay', c['replay_sample_count'])
        for role, m in c['models'].items():
            print(role, 'AUROC', round(m['auroc'], 5), 'threshold', m['logged_threshold'] or m['threshold_consistent_interval'],
                  'errors', {k: (v['errors'], v['n']) for k,v in m['slices'].items()},
                  'slice AUC', {k: round(v['auroc_vs_supported'],5) for k,v in m['slices'].items() if k != 'supported'})
        print('delta CI', c['paired_auroc_delta_ci95'])
