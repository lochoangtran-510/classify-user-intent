"""Persist inference intent before dispatch; never retry an ambiguous GPU call."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime

from intent_mlops.domain import PredictionResult
from intent_mlops.inference.gateway import RemoteInferenceError


class JournaledGateway:
    def __init__(self, gateway, root, commit, max_requests=1000):
        self.gateway, self.root, self.commit = gateway, root, commit
        self.manifest, self.manifest_sha256 = gateway.manifest, gateway.manifest_sha256
        self.max_requests = max_requests
        root.mkdir(parents=True, exist_ok=True)

    def path(self, source):
        key = hashlib.sha256((self.manifest_sha256 + source['event_id']).encode()).hexdigest()
        return self.root / (key + '.json')

    def predict_event(self, source):
        path = self.path(source)
        if path.exists():
            record = json.loads(path.read_text())
            if record['text'] != source['text']:
                raise RemoteInferenceError('Journal request identity changed')
            if record['status'] != 'COMPLETE':
                raise RemoteInferenceError('GPU call outcome uncertain; operator recovery required')
            return PredictionResult(**record['prediction'])
        if sum(1 for _ in self.root.glob('*.json')) >= self.max_requests:
            raise RemoteInferenceError('Automated inference request budget exhausted')
        record = {'status': 'DISPATCHING', 'event_id': source['event_id'], 'text': source['text'],
                  'timestamp': datetime.now(UTC).isoformat(), 'manifest_sha256': self.manifest_sha256}
        self._save(path, record)
        prediction = self.gateway.predict(source['text'])
        self._save(path, {**record, 'status': 'COMPLETE', 'prediction': asdict(prediction)})
        return prediction

    def event_timestamp(self, source, fallback):
        return json.loads(self.path(source).read_text())['timestamp']

    def _save(self, path, value):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(value))
        tmp.replace(path)
        self.commit()
