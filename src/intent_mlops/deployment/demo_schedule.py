"""CPU-only monitoring tick; intentionally not a thesis retraining controller."""
from __future__ import annotations

import hashlib
import json


async def monitor_tick(invoke):
    async def call(method, path, query='', body=b'', key=None):
        result = await invoke(method, path, query, body, key)
        if result['status'] >= 400:
            raise RuntimeError(f'Monitoring tick failed: HTTP {result["status"]}')
        return json.loads(result['body'])

    state = await call('GET', '/dashboard/state')
    if state['counts']['prediction_events'] < 250:
        return {'status': 'WAITING_FOR_DATA', 'minimum': 250,
                'available': state['counts']['prediction_events'], 'gpu_calls': 0}
    events = await call('GET', '/events', 'limit=250')
    previous = max((w['end_time'] for w in state['monitoring']), default='')
    if len(events) != 250 or any(e['timestamp'] <= previous for e in events):
        return {'status': 'NO_NEW_FULL_WINDOW', 'gpu_calls': 0}
    identity = hashlib.sha256(json.dumps(sorted(e['event_id'] for e in events)).encode()).hexdigest()
    result = await call('POST', '/monitoring/run', body=b'{}', key=f'schedule-monitor-{identity}')
    return {'status': 'MONITORED', 'monitoring': result, 'gpu_calls': 0,
            'scope': 'latest-demo-window-not-thesis-protocol'}
