"""Verify a downloaded full-stream checkpoint and summarize actual cycle evidence."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.simulation.continuation import ReadOnlyRepository, load_lock
from intent_mlops.simulation.cycle_checkpoint import inspect_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def summarize(directory: Path) -> dict:
    state = json.loads((directory / 'remote-state.json').read_text())
    lock = load_lock(ROOT / 'configs/full_stream_continuation_lock.json', ROOT)
    checkpoint = directory / 'checkpoint'
    inspected = inspect_checkpoint(checkpoint, state['resume_checkpoint'],
        ROOT / 'data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl', lock['protocol'])
    events = inspected['events']
    old = ROOT / 'runtime/modal/audit-20260927/checkpoint'
    original = ReadOnlyRepository(old / 'app.db').list_prediction_events(4001)
    current = {e.event_id: e for e in events}
    for event in original:
        a, b = asdict(event), asdict(current[event.event_id])
        a.pop('review_status'); b.pop('review_status')
        if a != b:
            raise ValueError('Original prediction prefix changed')
    resolved = {r['sample_id']: r for r in inspected['resolved']}
    if any(resolved.get(r['sample_id']) != r for r in read_jsonl(old / 'resolved-reviews.jsonl')):
        raise ValueError('Original resolved review changed')
    decisions = {sha256_file(p): (p, json.loads(p.read_text()))
                 for p in directory.rglob('decision*.json')}
    cycles = []
    for cycle in state['completed_cycles']:
        if cycle['decision_sha256'] not in decisions:
            raise ValueError('Missing cycle decision evidence')
        path, decision = decisions[cycle['decision_sha256']]
        if decision['accepted'] != cycle['accepted']:
            raise ValueError('Decision history mismatch')
        estimates = decision['estimates']
        cycles.append({**cycle, 'decision_file': str(path.relative_to(directory)),
            'comparison_id': decision['comparison_id'], 'reasons': decision['reasons'],
            'old_intents': estimates['old']['intent_count'],
            'new_intents': estimates['new']['intent_count'],
            'old_champion_f1': estimates['old']['champion_macro_f1'],
            'old_candidate_f1': estimates['old']['candidate_macro_f1'],
            'new_candidate_f1': estimates['new']['candidate_macro_f1']['point'],
            'ood_champion_f1': estimates['ood']['champion_f1'],
            'ood_candidate_f1': estimates['ood']['candidate_f1'],
            'ood_delta_lower': estimates['ood']['delta_f1']['lower']})
    selected = sum(len(s['selected']) for s in inspected['selections'])
    terminal = state['phase'] == 'COMPLETED' and inspected['count'] == 6000
    sequences = {e.event_id: i for i, e in enumerate(events, 1)}
    pending = [{'window': observation.window_id, 'count': len(selection.selected),
                'cohort_due_sequence': max(sequences[x.candidate.sample_id]
                                          for x in selection.selected)
                                       + lock['protocol']['review']['oracle_delay_requests']}
               for _, observation, selection, _, _ in inspected['pending']]
    result = {'complete': terminal, 'phase': state['phase'],
        'events_processed': inspected['count'], 'monitoring_windows': len(inspected['observations']),
        'review_selected': selected, 'review_resolved': len(resolved),
        'review_pending': selected - len(resolved),
        'pending_cohorts': pending,
        'review_resolved_by_stratum': dict(Counter(r['stratum'] for r in resolved.values())),
        'model_request_counts': dict(Counter(e.prediction.model_version for e in events)),
        'champion': state['active_transition']['model_version'],
        'prefix_4000_predictions_unchanged': True, 'prefix_750_reviews_unchanged': True,
        'checkpoint_sha256': state['resume_checkpoint']['checkpoint_sha256'],
        'protocol_sha256': lock['protocol_sha256'], 'cycles_since_3046': cycles,
        'terminal_review_policy': lock['protocol']['execution']['terminal_review_policy'],
        'inference_recovery': state.get('inference_recovery'),
        'independent_confirmation': False, 'evaluation_mode': 'development'}
    (directory / 'verified-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
