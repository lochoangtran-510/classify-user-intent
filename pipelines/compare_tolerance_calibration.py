"""Lock then evaluate one new calibration rule on reused detector-only validation."""
import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from intent_mlops.evaluation.promotion import _wilson_upper
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.pseudo_unknown import budget_threshold, masked_distance
from intent_mlops.retraining.tolerance_calibration import tolerance_threshold
from pipelines.run_pseudo_unknown import PREPARED, ROOT, VALIDATION

FEATURES = ROOT / 'runtime/kaggle/pseudo-unknown-features/detector_features'
OUTPUT = ROOT / 'runtime/experiments/tolerance-calibration-v1'


def lock():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    paths = [PREPARED / 'plan.json', VALIDATION, FEATURES / 'manifest.json',
             ROOT / 'src/intent_mlops/retraining/tolerance_calibration.py', Path(__file__),
             ROOT / 'configs/promotion_development.yaml',
             ROOT / 'configs/full_stream_continuation_lock.json']
    plan = {'locked_at': datetime.now(UTC).isoformat(), 'alpha': .03, 'confidence': .95,
            'methods': ['current_quantile_3pct', 'tolerance_95pct'],
            'selection': 'all five folds: Wilson known-FPR upper <= .03 AND pseudo recall >= baseline; at least one strict recall improvement',
            'mode': 'reused_validation_detector_only_development',
            'test_access': False, 'promotion_eligible': False,
            'limitations': ['adapter saw hidden intents', 'audit already used in prior research',
                            'no IID or independent confirmation claim',
                            'selection is a screening rule, not G1-G5'],
            'sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}}
    (OUTPUT / 'lock.json').write_text(json.dumps(plan, indent=2) + '\n')


def evaluate():
    started = perf_counter()
    if (OUTPUT / 'results.json').exists():
        raise ValueError('Preserve existing results')
    config = json.loads((OUTPUT / 'lock.json').read_text())
    for path, digest in config['sha256'].items():
        assert sha256_file(ROOT / path) == digest
    plan = json.loads((PREPARED / 'plan.json').read_text())
    manifest = json.loads((FEATURES / 'manifest.json').read_text())
    assert manifest['plan_sha256'] == sha256_file(PREPARED / 'plan.json')
    assert manifest['adapter_sha256'] == plan['adapter_sha256']
    assert not manifest['training_performed'] and not manifest['test_accessed']
    for name, digest in manifest['artifact_sha256'].items():
        assert sha256_file(FEATURES / name) == digest
    frame = pd.read_parquet(VALIDATION)
    assert sha256_file(VALIDATION) == plan['validation_sha256']
    assert frame.source_sample_id.is_unique
    assert json.loads((FEATURES / 'event_ids.json').read_text()) == frame.source_sample_id.tolist()
    assert json.loads((FEATURES / 'labels.json').read_text()) == plan['labels']
    matrix = np.load(FEATURES / 'distances.npy', allow_pickle=False)
    assert matrix.shape == (len(frame), len(plan['labels'])) and np.isfinite(matrix).all()
    parity = float(np.abs(matrix.min(axis=1) - frame.prototype_distance).max())
    assert parity <= plan['config']['feature_parity_max_abs_error']
    calibration = frame.source_sample_id.isin(plan['calibration_ids']).to_numpy()
    results = []
    for name, hidden in [('full_bank', [])] + [(f'fold_{i+1}', h) for i, h in enumerate(plan['folds'])]:
        pseudo = frame.original_label.isin(hidden).to_numpy()
        known = frame.category.eq('known').to_numpy() & ~pseudo
        oos = frame.category.eq('true_oos').to_numpy()
        scores = masked_distance(matrix, plan['labels'], hidden)
        data = scores[calibration & known]
        t_new, rank = tolerance_threshold(data, config['alpha'], config['confidence'])
        thresholds = {'current_quantile_3pct': budget_threshold(data, config['alpha']),
                      'tolerance_95pct': t_new}
        record = {'fold': name, 'calibration_n': len(data), 'tolerance_rank': rank,
                  'methods': {}}
        for method, threshold in thresholds.items():
            pred = scores >= threshold
            metrics = {'threshold': threshold,
                       'ood_f1': f1_score((pseudo | oos)[~calibration], pred[~calibration])}
            for group, mask in [('known', known), ('pseudo', pseudo), ('true_oos', oos)]:
                audit = mask & ~calibration
                n, flagged = int(audit.sum()), int(pred[audit].sum())
                metrics[group] = {'n': n, 'flagged': flagged, 'rate': flagged/n if n else None}
            k = metrics['known']
            metrics['known_fpr_upper'] = _wilson_upper(k['flagged'], k['n'], config['confidence'])
            record['methods'][method] = metrics
        results.append(record)
    folds = results[1:]
    selected = all(r['methods']['tolerance_95pct']['known_fpr_upper'] <= .03 and
                   r['methods']['tolerance_95pct']['pseudo']['rate'] >=
                   r['methods']['current_quantile_3pct']['pseudo']['rate'] for r in folds)
    selected = selected and any(r['methods']['tolerance_95pct']['pseudo']['rate'] >
                               r['methods']['current_quantile_3pct']['pseudo']['rate'] for r in folds)
    report = {'mode': config['mode'], 'selected': selected, 'promotion_eligible': False,
              'additional_labels': 0, 'training_jobs': 0, 'inference_jobs': 0,
              'elapsed_cpu_wall_seconds': perf_counter()-started,
              'feature_parity_max_abs': parity, 'lock_sha256': sha256_file(OUTPUT / 'lock.json'),
              'results': results, 'limitations': config['limitations']}
    (OUTPUT / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['lock', 'evaluate'])
    args = parser.parse_args()
    lock() if args.action == 'lock' else evaluate()
