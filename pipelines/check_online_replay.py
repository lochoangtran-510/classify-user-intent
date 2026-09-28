"""Bounded, resumable operational replay against an isolated Modal demo API.

Uses Stage-0 training examples plus explicit synthetic OOS probes, never thesis
stream/oracle/test data. This is an integration check, not model evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def request(client, method, path, payload=None, key=None):
    """Retry only transient failures, preserving the exact idempotency key."""
    for attempt in range(3):
        try:
            response = client.request(method, path, json=payload,
                                      headers={'Idempotency-Key': key} if key else {})
            if response.status_code not in {429, 502, 503, 504}:
                response.raise_for_status()
                return response.json()
            response.raise_for_status()
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in {
                429, 502, 503, 504
            }:
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def prepare_plan(output: Path):
    path = output / 'plan.json'
    source = ROOT / 'data/processed/clinc_cgid_90_20_20_20_v1/initial_train_stage0.jsonl'
    known = [json.loads(line) for line in source.read_text().splitlines()
             if json.loads(line)['label'] != 'oos'][:200]
    rows = [{'text': row['text'], 'label': row['label'], 'origin': 'stage0_training'}
            for row in known]
    # Repeat an explicit probe to test an operational alert, not accuracy.
    rows += [{'text': 'Explain quantum entanglement and black hole evaporation',
              'label': 'oos', 'origin': 'synthetic_ood_probe'} for _ in range(50)]
    plan = {'kind': 'isolated-operational-replay', 'rows': rows,
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    plan['id'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:20]
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError('Replay plan changed; use a new isolated deployment and output')
    write_json(path, plan)
    return plan


def replay(client, output: Path):
    plan = prepare_plan(output)
    report_path = output / 'before-restart.json'
    health = request(client, 'GET', '/health')
    if health['environment'] != 'modal-isolated-demo':
        raise ValueError('Expected isolated demo')
    for i, row in enumerate(plan['rows']):
        path = output / 'responses' / f'{i:04d}.json'
        if path.exists():
            continue
        result = request(client, 'POST', '/predict', {'text': row['text']},
                         f"{plan['id']}-predict-{i}")
        write_json(path, result)
        if (i + 1) % 25 == 0:
            print(f'Persisted {i + 1}/250 predictions', flush=True)
    results = [json.loads((output / 'responses' / f'{i:04d}.json').read_text())
               for i in range(250)]
    repeated = request(client, 'POST', '/predict', {'text': plan['rows'][-1]['text']},
                       f"{plan['id']}-predict-249")
    assert repeated == results[-1], 'Retry changed stored response'
    monitoring = request(client, 'POST', '/monitoring/run', {}, f"{plan['id']}-monitor")
    assert monitoring['metrics']['sample_count'] == 250
    assert monitoring['metrics']['trigger_status'] == 'DRIFT_ALERT', monitoring
    assert 'HIGH_OOD_RATE' in monitoring['trigger_reasons']
    selected = next((i for i in range(200, 250) if results[i]['ood']), None)
    assert selected is not None, 'No synthetic probe reached review queue'
    event_id = results[selected]['event_id']
    review = request(client, 'POST', f'/reviews/{event_id}/complete',
                     {'label': 'oos', 'result': 'TRUE_OOS'}, f"{plan['id']}-review")
    events = request(client, 'GET', '/events?limit=1000')
    state = request(client, 'GET', '/dashboard/state')
    assert len(events) == 250 and state['counts']['prediction_events'] == 250
    assert {e['event_id'] for e in events} == {e['event_id'] for e in results}
    assert state['counts']['drift_windows'] == 1
    assert state['counts']['retrain_jobs'] == 0
    report = {'plan_id': plan['id'], 'prediction_source': 'live_modal_gpu',
              'not_thesis_evaluation': True, 'health': health, 'counts': state['counts'],
              'event_ids': sorted(e['event_id'] for e in events),
              'monitoring': monitoring, 'review': review,
              'model': request(client, 'GET', '/models/current'), 'idempotency_verified': True}
    write_json(report_path, report)
    print('Replay, monitoring, review and duplicate retry checks passed', flush=True)


def verify(client, output: Path):
    before = json.loads((output / 'before-restart.json').read_text())
    state = request(client, 'GET', '/dashboard/state')
    events = request(client, 'GET', '/events?limit=1000')
    reviews = request(client, 'GET', '/reviews?limit=1000')
    assert state['counts'] == before['counts']
    assert sorted(e['event_id'] for e in events) == before['event_ids']
    assert any(r['event_id'] == before['review']['event_id'] and r['status'] == 'REVIEWED'
               and r['human_label'] == 'oos' for r in reviews)
    assert any(w['window_id'] == before['monitoring']['metrics']['window_id']
               for w in state['monitoring'])
    assert request(client, 'GET', '/models/current') == before['model']
    write_json(output / 'after-restart.json', {'counts': state['counts'],
               'events_preserved': True, 'review_preserved': True,
               'monitoring_preserved': True, 'champion_preserved': True})
    print('Restart verification passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('--api', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--secrets', type=Path,
                        default=ROOT / 'runtime/modal/demo-access/secrets.json')
    args = parser.parse_args()
    # Never allow the deployed public demo or arbitrary hosts as a replay target.
    url = httpx.URL(args.api)
    if (url.scheme != 'https' or not url.host.endswith('.modal.run')
            or '--intent-thesis-demo-replay-' not in url.host):
        raise ValueError('Replay requires a separate intent-thesis-demo-replay-* app')
    secrets = json.loads(args.secrets.read_text())
    with httpx.Client(base_url=args.api, timeout=360, trust_env=False,
                      headers={'Authorization': 'Bearer ' + secrets['INTENT_API_TOKEN']}) as client:
        (replay if args.action == 'run' else verify)(client, args.output)


if __name__ == '__main__':
    main()
