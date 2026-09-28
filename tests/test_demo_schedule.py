import asyncio
import json

import pytest

from intent_mlops.deployment.demo_schedule import monitor_tick


def test_scheduler_waits_without_gpu_or_writes():
    calls = []

    async def invoke(*args):
        calls.append(args)
        return {'status': 200, 'body': json.dumps({'counts': {'prediction_events': 2}})}

    assert asyncio.run(monitor_tick(invoke))['status'] == 'WAITING_FOR_DATA'
    assert len(calls) == 1 and calls[0][0] == 'GET'


def test_scheduler_retries_same_window_with_same_key_and_skips_completed_window():
    writes = []
    monitoring = []

    async def invoke(method, path, query, body, key):
        if path == '/dashboard/state':
            value = {'counts': {'prediction_events': 250}, 'monitoring': monitoring}
        elif path == '/events':
            value = [{'event_id': str(i), 'timestamp': f'{i:04d}'} for i in range(250)]
        else:
            writes.append(key)
            value = {'metrics': {'window_id': 'one-window'}}
        return {'status': 200, 'body': json.dumps(value)}

    assert asyncio.run(monitor_tick(invoke))['status'] == 'MONITORED'
    assert asyncio.run(monitor_tick(invoke))['status'] == 'MONITORED'
    assert writes[0] == writes[1]
    monitoring.append({'end_time': '0249'})
    assert asyncio.run(monitor_tick(invoke))['status'] == 'NO_NEW_FULL_WINDOW'
    assert len(writes) == 2


def test_scheduler_surfaces_storage_lock_failures():
    async def invoke(*args):
        return {'status': 503, 'body': '{}'}

    with pytest.raises(RuntimeError, match='503'):
        asyncio.run(monitor_tick(invoke))
