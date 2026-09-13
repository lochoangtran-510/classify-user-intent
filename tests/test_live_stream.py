import json
from types import SimpleNamespace

import pytest

from intent_mlops.domain import PredictionResult
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.simulation.batch_replay import replay_batch
from intent_mlops.simulation.live_stream import LiveStreamController
from tests.test_batch_replay import make_batch, small_policy


@pytest.mark.parametrize("stop_after,fail_at", [(2, None), (12, 3), (12, None)])
@pytest.mark.parametrize("cluster", [False, True])
def test_live_stream_only_sends_public_text_and_preserves_delay(tmp_path, stop_after, fail_at, cluster):
    bundle, stream, oracle = make_batch(tmp_path)
    manifest = json.loads((bundle / "stream_manifest.json").read_text())
    manifest["threshold"] = .1
    (bundle / "predictions.jsonl").unlink()  # Live mode must not depend on precomputed outputs.
    calls = []
    def predict(text):
        assert isinstance(text, str)
        calls.append(text)
        if len(calls) == fail_at:
            raise RemoteInferenceError("GPU unavailable")
        return PredictionResult("domain", "old", .99, {}, "v0", "s0", 20,
                                detector_score=.01, server_latency_ms=10, cold_start=False)
    gateway = SimpleNamespace(manifest=manifest, manifest_sha256="fixture", predict=predict)
    draft, settings, training = small_policy()
    embedded = []
    def encoder(rows):
        import numpy as np

        assert all(set(r) == {"text", "event_id"} for r in rows)
        assert all(r["text"] in calls for r in rows)
        assert len(rows) == settings["selected"]["window_size"]
        embedded.extend(r["event_id"] for r in rows)
        assert len(embedded) == len(set(embedded))
        return {r["event_id"]: np.array([1., float(i + 1)]) for i, r in enumerate(rows)}
    output = tmp_path / "out"
    result = replay_batch(bundle=bundle, stream=stream, oracle=oracle, output=output,
                          draft=draft, settings=settings, training_policy=training,
                          live_gateway=gateway, limit=12, wall_clock=True,
                          before_event=lambda: len(calls) < stop_after,
                          window_encoder=encoder if cluster else None)
    assert result["prediction_source"] == "live_modal_gpu"
    if stop_after == 2 or fail_at:
        assert result["events_processed"] == 2
        assert result["review_samples_resolved"] == 0
        assert bool(result["inference_error"]) == bool(fail_at)
    else:
        if cluster:
            assert embedded
            assert result["review_strategy"] == "cluster"
        assert result["first_retrain_request"]
        reviews = [json.loads(line) for line in (output / "resolved-reviews.jsonl").read_text().splitlines()]
        assert {r["stratum"] for r in reviews} == {"DISCOVERY", "RANDOM_AUDIT"}
        assert all(r["released_at_sequence"] >= int(r["sample_id"][1:]) + 2 for r in reviews)


def test_controller_rejects_duplicates_stops_and_preserves_restart_state(tmp_path, monkeypatch):
    import threading

    import intent_mlops.simulation.live_stream as module

    started = threading.Event()
    release = threading.Event()
    def wait_run(self):
        started.set()
        release.wait(5)
    monkeypatch.setattr(module.LiveStreamController, "_run", wait_run)
    controller = LiveStreamController(tmp_path, None)
    try:
        with pytest.raises(ValueError, match="review"):
            controller.start("batch", 1, 10, "invalid")
        with pytest.raises(ValueError, match="unavailable"):
            controller.start("live", 1, 10)
        info = controller.start("batch", 1, 10)
        assert started.wait(2)
        with pytest.raises(ValueError, match="already"):
            controller.start("batch", 1, 10)
        assert controller.set_rate(2)["rate"] == 2
        with pytest.raises(ValueError):
            controller.set_rate(float("nan"))
        assert controller.stop()["status"] == "STOPPING"
        assert controller.stop_event.is_set()
        with pytest.raises(ValueError):
            controller.close()
        recovered = LiveStreamController(tmp_path, None)
        assert recovered.state()["status"] == "INTERRUPTED"
        assert recovered.state()["session_id"] == info["session_id"]
    finally:
        release.set()
        controller.thread.join(2)
