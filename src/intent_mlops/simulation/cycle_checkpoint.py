"""Validated replay boundary used between automated continual-learning cycles."""
from __future__ import annotations

import json
from pathlib import Path

from intent_mlops.inference.batch import public_stream, read_jsonl, sha256_file
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.evidence import ReviewStratum, canonical_sha256
from intent_mlops.retraining.monitoring import WindowObservation
from intent_mlops.retraining.review_selection import (
    ReviewCandidate,
    ReviewSelection,
    SelectedReview,
)
from intent_mlops.simulation.continuation import ReadOnlyRepository

FILES = ('app.db', 'accumulator.json', 'summary.json', 'resolved-reviews.jsonl',
         'review-selection.jsonl', 'monitoring.jsonl')


def seal_checkpoint(source: Path, protocol: dict, *, last_retrain_sequence: int,
                    last_failed_payload: str | None, transition: dict | None = None):
    payload = {'kind': 'continual-cycle-v1', 'protocol_sha256': canonical_sha256(protocol),
               'files': {name: sha256_file(source / name) for name in FILES},
               'last_retrain_sequence': last_retrain_sequence,
               'last_failed_payload': last_failed_payload, 'transition': transition}
    return {'checkpoint': payload, 'checkpoint_sha256': canonical_sha256(payload)}


def inspect_checkpoint(source: Path, envelope: dict, stream: Path, protocol: dict):
    payload = envelope['checkpoint']
    if (payload['kind'] != 'continual-cycle-v1'
            or canonical_sha256(payload) != envelope['checkpoint_sha256']
            or payload['protocol_sha256'] != canonical_sha256(protocol)):
        raise ValueError('Cycle checkpoint identity mismatch')
    if set(payload['files']) != set(FILES):
        raise ValueError('Incomplete cycle checkpoint')
    for name, digest in payload['files'].items():
        if sha256_file(source / name) != digest:
            raise ValueError(f'Cycle checkpoint changed: {name}')
    summary = json.loads((source / 'summary.json').read_text())
    count = summary['events_processed']
    public = public_stream(stream)
    sequences = {row['event_id']: i for i, row in enumerate(public, 1)}
    repository = ReadOnlyRepository(source / 'app.db')
    by_id = {e.event_id: e for e in repository.list_prediction_events(len(public) + 1)}
    if set(by_id) != {r['event_id'] for r in public[:count]}:
        raise ValueError('Cycle checkpoint is not the exact consumed prefix')
    events = [by_id[r['event_id']] for r in public[:count]]
    if any(e.text != r['text'] for e, r in zip(events, public[:count], strict=True)):
        raise ValueError('Cycle checkpoint text mismatch')
    resolved = read_jsonl(source / 'resolved-reviews.jsonl')
    selections = read_jsonl(source / 'review-selection.jsonl')
    observations = read_jsonl(source / 'monitoring.jsonl')
    resolved_ids = {r['sample_id'] for r in resolved}
    if len(resolved_ids) != len(resolved) or not resolved_ids <= set(by_id):
        raise ValueError('Invalid resolved review IDs')
    actual = {r['sample_id']: r for r in repository.list_structured_review_records()}
    if set(actual) != resolved_ids or any(
        any(row.get(k) != value for k, value in actual[row['sample_id']].items())
        for row in resolved
    ):
        raise ValueError('Persisted reviews differ from checkpoint')
    selected = protocol['retrain']['selected']
    size = selected['window_size']
    if len(observations) != count // size or len(selections) != len(observations):
        raise ValueError('Incomplete monitoring checkpoint')
    pending, alerts = [], 0
    baseline = protocol['monitoring_baseline']
    for number, (observation, choice) in enumerate(zip(observations, selections, strict=True), 1):
        cohort = events[(number - 1) * size:number * size]
        obs = WindowObservation(**observation)
        mixed = len({e.prediction.model_version for e in cohort}) != 1
        if not mixed:
            expected = WindowObservation.from_events(obs.window_id, cohort,
                low_confidence_threshold=protocol['retrain']['monitoring']['low_confidence_threshold'])
            if obs != expected:
                raise ValueError('Monitoring checkpoint differs from predictions')
        elif obs.champion_version != 'MODEL_TRANSITION':
            raise ValueError('Mixed-model window not marked')
        if choice['selected_at_sequence'] != number * size or choice['window_id'] != obs.window_id:
            raise ValueError('Review chronology mismatch')
        anomalous = obs.oos_rate > baseline['oos_rate_threshold'] or obs.low_conf_rate > baseline['low_conf_rate_threshold']
        alerts = alerts + 1 if anomalous and not mixed else 0
        members = tuple(SelectedReview(ReviewCandidate(**x['candidate']), ReviewStratum(x['stratum']),
                                       x['inclusion_probability']) for x in choice['selected'])
        candidates = {e.event_id: ReviewCandidate.from_prediction(e) for e in cohort}
        ids = {m.candidate.sample_id for m in members}
        if len(ids) != len(members) or any(candidates.get(m.candidate.sample_id) != m.candidate for m in members):
            raise ValueError('Review selection differs from predictions')
        if ids & resolved_ids and not ids <= resolved_ids:
            raise ValueError('Partially resolved cohort')
        if not ids <= resolved_ids:
            pending.append((number, obs, ReviewSelection(members, choice['population_size'],
                choice['requested_budget'], choice['discovery_count'], choice['audit_count']), alerts, cohort))
        for row in (r for r in resolved if r['sample_id'] in ids):
            due = max(number * size, max(sequences[i] for i in ids)
                      + protocol['review'].get('oracle_delay_requests', 0))
            if not due <= row['released_at_sequence'] <= count:
                raise ValueError('Invalid review release sequence')
    accumulator = NewIntentAccumulatorStore(source / 'accumulator.json')
    for record in accumulator.records():
        if record.sample_id not in resolved_ids or any(
            next(r for r in resolved if r['sample_id'] == record.sample_id).get(k) != v
            for k, v in record.to_dict().items()
        ):
            raise ValueError('Accumulator review provenance mismatch')
    if not 0 <= payload['last_retrain_sequence'] <= count:
        raise ValueError('Invalid cooldown anchor')
    transition = payload.get('transition')
    if transition and summary.get('champion_version') != transition['model_version']:
        alerts = 0
    return {'count': count, 'events': events, 'resolved': resolved, 'selections': selections,
            'observations': observations, 'pending': pending, 'alerts': alerts,
            'current_window': events[count // size * size:],
            'last_retrain_sequence': payload['last_retrain_sequence'],
            'last_retrain_window': payload['last_retrain_sequence'] // size,
            'last_failed_payload': payload['last_failed_payload'],
            'skipped_legacy_windows': summary.get('legacy_windows_excluded_from_policy', [])}
