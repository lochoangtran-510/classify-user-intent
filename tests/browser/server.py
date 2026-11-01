"""Isolated CPU-only website for browser acceptance; never import into deployment."""
import os
import sys
import threading
import time
from pathlib import Path

import uvicorn
import yaml

# A developer's cloud/auth environment must not leak into this local fixture.
for name in ('LUMA_OIDC_CONFIG', 'LUMA_GATEWAY_CONFIG', 'SUPPORT_SECURE_COOKIE'):
    os.environ.pop(name, None)
os.environ['LUMA_INTAKES_PER_MINUTE'] = '200'
workspace = Path(sys.argv[1])
config = yaml.safe_load(Path('configs/support_mock.yaml').read_text())
config['paths'] = {key: str(workspace / key) for key in config['paths']}
config['paths']['database'] = str(workspace / 'browser.db')
config_path = workspace / 'config.yaml'
config_path.write_text(yaml.safe_dump(config))
os.environ['INTENT_MLOPS_CONFIG'] = str(config_path)

from apps.assistant.main import create_assistant_app
from intent_mlops.inference.gateway import RemoteInferenceError

app = create_assistant_app(config_path, demo_login=True)
with app.state.support_store.connect(write=True) as connection:
    connection.executemany('INSERT INTO support_users VALUES (?, ?, ?)', [
        (f'customer-browser-{i}', f'Browser User {i}', 'CUSTOMER') for i in range(4)
    ])
predict = app.state.container.prediction_service.predict
slot = threading.Semaphore(1)
rows = []


def queued_predict(text, **kwargs):
    arrival = time.perf_counter()
    with slot:
        started = time.perf_counter()
        try:
            time.sleep(1.0 if 'slow' in text else 0.2)
            if 'unavailable' in text:
                raise RemoteInferenceError('Injected local failure')
            return predict(text, **kwargs)
        finally:
            rows.append({'text': text, 'arrival_s': arrival, 'started_s': started,
                         'queue_ms': (started - arrival) * 1000,
                         'service_ms': (time.perf_counter() - started) * 1000})


app.state.container.prediction_service.predict = queued_predict


@app.get('/__test/metrics')
async def test_metrics():
    return {'mode': 'local-mock-with-one-synthetic-inference-slot', 'rows': list(rows)}


uvicorn.run(app, host='127.0.0.1', port=int(sys.argv[2]), log_level='error')
