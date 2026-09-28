import json
import sqlite3
from types import SimpleNamespace

import pytest

from intent_mlops.domain import PredictionResult
from intent_mlops.inference.batch import sha256_file
from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.simulation.batch_replay import replay_batch, write_json
from intent_mlops.simulation.transition_recovery import (
    inspect_transition_checkpoint,
    load_checkpoint,
)
from tests.test_continuation import encoder, prepare


def fixture(tmp_path):
    bundle, stream, oracle, original, lock, draft, settings, training = prepare(tmp_path, 6)
    import gc
    gc.collect()
    manifest = json.loads((bundle / "stream_manifest.json").read_text())
    manifest.update(model_version="v1", schema_version="s1", threshold=.1,
                    intent_to_domain={"old": "domain", "new": "discovered"})
    path = tmp_path / "serving.json"
    write_json(path, manifest)
    lock["protocol"]["champion_transition"] = {
        "model_version": "v1", "promoted_at": "2026-09-20", "serving_manifest": str(path)}
    lock["protocol_sha256"] = canonical_sha256(lock["protocol"])
    calls = []

    def predict(text):
        calls.append(text)
        return PredictionResult("domain", "old", .99, {}, "v1", "s1", 20,
                                detector_score=.01, server_latency_ms=10, cold_start=False)

    gateway = SimpleNamespace(manifest=manifest, manifest_sha256="fixture", predict=predict)
    interrupted = tmp_path / "interrupted"
    kwargs = {"bundle": bundle, "stream": stream, "oracle": oracle, "draft": draft,
        "settings": settings, "training_policy": training, "live_gateway": gateway,
        "continuation": lock, "continuation_source": original, "window_encoder": encoder}
    replay_batch(output=interrupted, limit=5, **kwargs)
    # Simulate shutdown before JSONL/summary finalization, with committed SQLite intact.
    for name in ("summary.json", "resolved-reviews.jsonl", "review-selection.jsonl", "monitoring.jsonl"):
        (interrupted / name).unlink()
    return interrupted, original, stream, oracle, lock, kwargs, calls


def test_resume_preserves_predictions_reviews_cooldown_and_matches_uninterrupted(tmp_path):
    source, original, stream, oracle, lock, kwargs, calls = fixture(tmp_path)
    import gc
    gc.collect()  # Close fixture SQLite handles before hashing immutable source files.
    before = {p.name: sha256_file(p) for p in source.iterdir() if p.is_file()}
    state = inspect_transition_checkpoint(source, original, stream, oracle, lock["protocol"])
    assert state["count"] == 11 and state["last_retrain_sequence"] == 6
    assert len(state["current_window"]) == 3 and state["alerts"] == 0
    pointer = tmp_path / "checkpoint.json"
    payload = {"source": str(source), "protocol_sha256": lock["protocol_sha256"],
               "source_sha256": before, "preserved_requests": 11}
    write_json(pointer, {"checkpoint": payload, "checkpoint_sha256": canonical_sha256(payload)})
    calls.clear()
    resumed = replay_batch(output=tmp_path / "resumed", limit=5, checkpoint_path=pointer, **kwargs)
    assert calls[0] == "request 12"
    uninterrupted = replay_batch(output=tmp_path / "uninterrupted", limit=10, **kwargs)
    for field in ("events_processed", "review_samples_resolved", "new_intent_counts",
                  "legacy_windows_excluded_from_policy", "first_retrain_request"):
        assert resumed[field] == uninterrupted[field]
    assert resumed["training_jobs_launched"] == 0
    assert {name: sha256_file(source / name) for name in before} == before
    evidence = json.loads((tmp_path / "resumed/evidence/window-0003.json").read_text())
    assert evidence["requests_since_last_retrain"] == resumed["events_processed"] - 6
    payload["preserved_requests"] = 10
    write_json(pointer, {"checkpoint": payload, "checkpoint_sha256": canonical_sha256(payload)})
    with pytest.raises(ValueError, match="count"):
        load_checkpoint(pointer, original, stream, oracle, lock["protocol"])


@pytest.mark.parametrize("mutation,match", [
    ("UPDATE prediction_events SET text='changed' WHERE id='e11'", "text"),
    ("UPDATE review_queue SET reviewed_at='early' WHERE event_id IN ('e5','e6','e7','e8')", "timing"),
    ("DELETE FROM review_queue WHERE event_id=(SELECT event_id FROM review_queue ORDER BY rowid DESC LIMIT 1)", "incomplete"),
    ("UPDATE drift_windows SET trigger_status='DRIFT_ALERT' WHERE window_id='window-0002'", "monitoring"),
])
def test_corrupt_recovery_fails_closed_before_gpu(tmp_path, mutation, match):
    source, original, stream, oracle, lock, _kwargs, calls = fixture(tmp_path)
    calls.clear()
    with sqlite3.connect(source / "app.db") as con:
        con.execute(mutation)
    with pytest.raises(ValueError, match=match):
        inspect_transition_checkpoint(source, original, stream, oracle, lock["protocol"])
    assert not calls
