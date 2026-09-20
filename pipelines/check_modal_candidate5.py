"""Fixed live smoke/parity and paired latency checks; no tuning or promotion."""
import json
import math
from dataclasses import asdict

import pandas as pd

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway


def main():
    output = ROOT / 'runtime/modal/candidate5-check'
    output.mkdir(exist_ok=True)
    if (output / 'plan.json').exists():
        raise ValueError('Existing check plan; do not silently repeat or replace results')
    validation = read_jsonl(ROOT / 'data/processed/clinc_cgid_90_20_20_20_v1/validation_pool.jsonl')
    old = set(json.loads((ROOT / 'configs/modal_v0_manifest.json').read_text())['intent_to_domain'])
    cand = set(json.loads((ROOT / 'configs/modal_candidate5_manifest.json').read_text())['intent_to_domain'])
    samples = [r for r in validation if r['label'] in old][:40]
    samples += [r for r in validation if r['label'] in cand-old][:5]
    samples += [r for r in validation if r['label'] == 'oos'][:5]
    plan = {'sample_ids': [r['sample_id'] for r in samples], 'score_tolerance': .005,
            'p95_latency_ratio_limit': 1.30, 'scope': 'paired sequential Modal roundtrip; cold excluded',
            'manifest_sha256': {role: sha256_file(ROOT / f'configs/modal_{name}_manifest.json')
                               for role, name in [('champion','v0'),('candidate','candidate5')]}}
    (output / 'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    reference = pd.read_parquet(ROOT / 'runtime/kaggle/stage2-paired-20260919/candidate_evaluation/validation_predictions.parquet').set_index('source_sample_id')
    gateways = {'champion': ModalPrototypeGateway(ROOT / 'configs/modal_v0_manifest.json'),
                'candidate': ModalPrototypeGateway(ROOT / 'configs/modal_candidate5_manifest.json', 'intent-candidate5-inference')}
    results = []
    with (output / 'requests.jsonl').open('w') as handle:
        for row in samples:
            pair = {'sample_id': row['sample_id']}
            for role, gateway in gateways.items():
                pair[role] = asdict(gateway.predict(row['text']))
            ref = reference.loc[row['sample_id']]
            pair['label_matches_kaggle'] = pair['candidate']['predicted_intent'] == ref['known_label']
            pair['score_delta'] = abs(pair['candidate']['detector_score'] - float(ref['prototype_distance']))
            results.append(pair)
            handle.write(json.dumps(pair)+'\n'); handle.flush()
    # Paired warm subset excludes an observation if either model had a cold start.
    warm = [r for r in results if all(r[k]['cold_start'] is False for k in gateways)]
    p95 = {k: sorted(r[k]['latency_ms'] for r in warm)[math.ceil(.95*len(warm))-1] for k in gateways}
    checks = {'all_outputs_valid': len(results)==50, 'parity_labels': all(r['label_matches_kaggle'] for r in results),
              'parity_scores': all(r['score_delta'] < .005 for r in results),
              'enough_warm_pairs': len(warm)>=40, 'p95_ratio': p95['candidate']/p95['champion']<=1.30}
    report = {'passed': all(checks.values()), 'checks': checks, 'warm_pairs': len(warm),
              'p95_ms': p95, 'p95_ratio': p95['candidate']/p95['champion'],
              'maximum_score_delta': max(r['score_delta'] for r in results),
              'label_mismatches': sum(not r['label_matches_kaggle'] for r in results),
              'plan': plan}
    (output / 'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not report['passed']:
        raise RuntimeError('Serving check failed; champion must remain V0')


if __name__ == '__main__':
    main()
