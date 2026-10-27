import json
from types import SimpleNamespace

import pytest

from intent_mlops.domain import PredictionResult
from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.simulation.batch_replay import replay_batch
from intent_mlops.simulation.live_stream import LiveStreamController
from tests.test_continuation import encoder, prepare


@pytest.mark.parametrize("source_limit", [6, 8])
def test_promoted_replay_preserves_old_reviews_and_excludes_mixed_policy_windows(tmp_path, source_limit):
    bundle, stream, oracle, source, lock, draft, settings, training = prepare(tmp_path, source_limit)
    manifest = json.loads((bundle / "stream_manifest.json").read_text())
    manifest.update(model_version="v1", schema_version="s1", threshold=.1,
                    intent_to_domain={"old": "domain", "new": "discovered"})
    lock["protocol"]["champion_transition"] = {"model_version": "v1", "promoted_at": "2026-09-20"}
    lock["protocol_sha256"] = canonical_sha256(lock["protocol"])
    calls = []

    def predict(text):
        calls.append(text)
        return PredictionResult("domain", "old", .99, {}, "v1", "s1", 20,
                                detector_score=.01, server_latency_ms=10, cold_start=False)

    gateway = SimpleNamespace(manifest=manifest, manifest_sha256="fixture", predict=predict)
    before = sha256_file(source / "accumulator.json")
    out = tmp_path / "promoted"
    summary = replay_batch(bundle=bundle, stream=stream, oracle=oracle, output=out,
                           draft=draft, settings=settings, training_policy=training,
                           live_gateway=gateway, continuation=lock, continuation_source=source,
                           limit=16, window_encoder=encoder)
    assert calls[0] == f"request {source_limit + 1}"
    assert summary["first_retrain_request"]["decision"]["champion_version"] == "v1"
    assert summary["first_retrain_request"]["at_sequence"] == 14
    assert summary["legacy_windows_excluded_from_policy"] == ["window-0002"]
    assert not (out / "evidence/window-0002.json").exists()
    assert "new" not in NewIntentAccumulatorStore(out / "accumulator.json").counts()
    confirmed = read_jsonl(out / "confirmed-new.jsonl")
    assert {r["label"] for r in confirmed} == {"new-b"}
    assert {r["source_model_version"] for r in confirmed} == {"v0", "v1"}
    evidence = json.loads((out / "evidence/window-0003.json").read_text())
    assert {r["source_model_version"] for r in evidence["window_reviews"]} == {"v1"}
    reviews = read_jsonl(out / "resolved-reviews.jsonl")
    assert all(r["released_at_sequence"] >= int(r["sample_id"][1:]) + 2 for r in reviews)
    assert sha256_file(source / "accumulator.json") == before
    assert summary["training_jobs_launched"] == 0


def test_promoted_controller_blocks_v0_fresh_replay_before_any_gpu(tmp_path):
    gateway = SimpleNamespace(manifest={"model_version": "v1"})
    controller = LiveStreamController(tmp_path, gateway)
    for mode in ("batch", "live"):
        with pytest.raises(ValueError, match="locked continuation"):
            controller.start(mode, 1, 10)


def test_promoted_controller_does_not_replay_consumed_requests_even_without_summary(tmp_path, monkeypatch):
    import sqlite3

    import intent_mlops.simulation.continuation as module

    _, _, _, source, *_ = prepare(tmp_path)
    runtime = tmp_path / "runtime"
    session = runtime / "sessions/interrupted"
    session.mkdir(parents=True)
    # Capture committed WAL too; copying only app.db can omit the entire schema.
    with sqlite3.connect(source / "app.db") as original, sqlite3.connect(session / "app.db") as copied:
        original.backup(copied)
    monkeypatch.setattr(module, "preflight", lambda *args: {"next_sequence": 7})
    controller = LiveStreamController(runtime, SimpleNamespace(manifest={"model_version": "v1"}))
    with pytest.raises(ValueError, match="already consumed"):
        controller.start("live", 1, 10, "cluster20", continuation=True)
    assert controller.thread is None
