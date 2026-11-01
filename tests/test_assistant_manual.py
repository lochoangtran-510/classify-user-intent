"""Explicit choices bypass inference without bypassing ownership or audit rules."""
import asyncio
from unittest.mock import Mock

import httpx
import pytest

from intent_mlops.assistant.catalog import CAPABILITIES
from intent_mlops.support.routing import FLOWS
from tests.test_assistant import execute
from tests.test_support_portal import app as app_fixture
from tests.test_support_portal import login

app = app_fixture


@pytest.mark.parametrize('flow', [*CAPABILITIES, *FLOWS])
def test_manual_intake_without_model_and_bound_idempotency(app, flow):
    app.state.container.prediction_service.predict = Mock(side_effect=AssertionError('model called'))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            auth = await login(client)
            headers = {**auth, 'Idempotency-Key': 'manual-choice'}
            body = {'text': 'An explicit choice', 'selected_flow': flow}
            first = await client.post('/assistant/api/requests', headers=headers, json=body)
            assert first.status_code == 200, first.text
            request = first.json()
            assert request['routing']['kind'] == 'USER_SELECTION'
            assert request['routing']['flow'] == flow
            assert (await client.post('/assistant/api/requests', headers=headers, json=body)).json() == request
            for changed in ({'text': body['text']}, {**body, 'selected_flow': 'calculator' if flow != 'calculator' else 'reminder'}, {**body, 'text': 'changed'}):
                assert (await client.post('/assistant/api/requests', headers=headers, json=changed)).status_code == 409
            with app.state.support_store.connect() as connection:
                row = connection.execute('SELECT event_id, prediction_json FROM support_requests WHERE id=?', (request['id'],)).fetchone()
                assert tuple(row) == (None, None)
            assert (await client.get('/assistant/api/activities', headers=auth)).json() == []
    asyncio.run(run())
    app.state.container.prediction_service.predict.assert_not_called()


def test_manual_confirmation_history_owner_and_saturated_inference(app):
    app.state.container.prediction_service.predict = Mock(side_effect=AssertionError('model called'))
    store = app.state.support_store
    # Both model slots for this user are occupied; manual intake must still work.
    store.claim_intake('customer-linh', 'slow-1', 'slow one')
    store.claim_intake('customer-linh', 'slow-2', 'slow two')

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            auth = await login(client)
            body = {'text': 'Create reminder', 'selected_flow': 'reminder'}
            response = await client.post('/assistant/api/requests', headers={**auth, 'Idempotency-Key': 'manual'}, json=body)
            assert response.status_code == 200, response.text
            request = response.json()
            params = {'title': 'Bring documents', 'due_at': '2099-01-01T08:00:00+07:00'}
            assert (await execute(client, auth, request['id'], 'reminder', params, confirmed=False)).status_code == 422
            result = await execute(client, auth, request['id'], 'reminder', params)
            assert result.status_code == 200, result.text
            activity = result.json()
            assert activity['selection']['source'] == 'USER_SELECTION'
            assert activity['selection']['suggested_handler'] is None
            assert len(activity['history']) == 1
            assert (await execute(client, auth, request['id'], 'reminder', params)).json() == activity
            assert len((await client.get('/assistant/api/activities', headers=auth)).json()) == 1
            other = await login(client, 'customer-minh')
            assert (await client.get('/assistant/api/requests/' + request['id'], headers=other)).status_code == 404
            assert (await client.get('/assistant/api/activities/' + activity['id'], headers=other)).status_code == 404
            for invalid in ('unknown', 'report_lost_card', ''):
                assert (await client.post('/assistant/api/requests', headers={**other, 'Idempotency-Key': 'bad'}, json={**body, 'selected_flow': invalid})).status_code == 422
            fake_suggestion = await client.post('/assistant/api/activities', headers={**auth, 'Idempotency-Key': 'fake'}, json={'request_id': request['id'], 'kind': 'calculator', 'parameters': {'expression': '1+1'}, 'selection_source': 'MODEL_SUGGESTION'})
            assert fake_suggestion.status_code in (409, 422)
    asyncio.run(run())
    app.state.container.prediction_service.predict.assert_not_called()
