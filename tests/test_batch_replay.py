from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from intent_mlops.inference.batch import load_batch_events, public_stream, read_jsonl, sha256_file
from intent_mlops.simulation.batch_replay import replay_batch, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def make_batch(root: Path, count: int = 12) -> tuple[Path, Path, Path]:
    bundle = root / "bundle"
    bundle.mkdir()
    public = [{"event_id": f"e{i}", "text": f"request {i}",
               "timestamp": f"2026-09-01T00:00:{i:02d}+00:00"} for i in range(1, count + 1)]
    stream = root / "stream.jsonl"
    write_jsonl(stream, public)
    write_jsonl(bundle / "public_stream.jsonl", public)
    write_jsonl(bundle / "predictions.jsonl", [
        {"event_id": row["event_id"], "known_label": "old", "explicit_oos_score": 0.01,
         "ood_score": 0.01} for row in public
    ])
    write_json(bundle / "threshold.json", {"detector_name": "prototype_cosine_distance", "threshold": 0.1})
    write_json(bundle / "label_schema.json", {"schema_version": "s0", "intents": [{"name": "old"}]})
    write_json(bundle / "stream_manifest.json", {
        "training_performed": False, "gradient_updates": 0,
        "threshold_recalibrated": False, "oracle_accessed": False,
        "confidence_kind": "known_scope_probability", "model_version": "v0",
        "schema_version": "s0", "intent_to_domain": {"old": "domain"}, "sample_count": count,
        "artifact_sha256": {name: sha256_file(bundle / name) for name in (
            "public_stream.jsonl", "predictions.jsonl", "threshold.json", "label_schema.json")},
    })
    oracle = root / "oracle.jsonl"
    write_jsonl(oracle, [{"event_id": row["event_id"], "arrival_sequence": i,
                         "label_release_sequence": i + 2, "true_intent": "new",
                         "benchmark_stage": "hidden"} for i, row in enumerate(public, 1)])
    return bundle, stream, oracle


def small_policy() -> tuple[dict, dict, dict]:
    draft = yaml.safe_load((ROOT / "configs/retrain_policy_stage1.yaml").read_text())
    settings = yaml.safe_load((ROOT / "configs/stream_development.yaml").read_text())
    settings["selected"].update(window_size=4, review_budget_per_window=2,
                                min_train_samples_per_new_intent=1, min_total_new_train_samples=2,
                                min_requests_since_last_retrain=4, max_ready_wait_windows=1)
    draft["sensitivity"] = {key: [value] for key, value in settings["selected"].items()}
    draft["traffic_estimation"]["min_random_audit_reviews"] = 1
    training = yaml.safe_load((ROOT / "configs/training_policy_stage1.yaml").read_text())
    return draft, settings, training


def test_batch_replay_retrains_on_reviewed_novelty_even_without_ood(tmp_path: Path) -> None:
    bundle, stream, oracle = make_batch(tmp_path)
    draft, settings, training = small_policy()
    output = tmp_path / "experiment"
    result = replay_batch(bundle=bundle, stream=stream, oracle=oracle, output=output,
                          draft=draft, settings=settings, training_policy=training)
    assert result["first_retrain_request"] is not None
    assert result["policy_frozen"] is False
    reviews = read_jsonl(output / "resolved-reviews.jsonl")
    assert {row["stratum"] for row in reviews} == {"DISCOVERY", "RANDOM_AUDIT"}
    assert all(row["released_at_sequence"] >= int(row["sample_id"][1:]) + 2 for row in reviews)
    confirmed = read_jsonl(output / "confirmed-new.jsonl")
    assert {row["sample_id"] for row in confirmed} == {row["sample_id"] for row in reviews}
    evidence = json.loads(next((output / "evidence").glob("*.json")).read_text())
    assert "benchmark_stage" not in json.dumps(evidence)
    assert evidence["suspicious_request_count"] == 0
    decision = result["first_retrain_request"]["decision"]
    assert decision["facts"]["unsupported_traffic"]["audit_samples"] == 1
    assert len(decision["output"]["selected_new_intents"]) == 1
    with pytest.raises(ValueError, match="empty"):
        replay_batch(bundle=bundle, stream=stream, oracle=oracle, output=output,
                     draft=draft, settings=settings, training_policy=training)


def test_replay_keeps_unreleased_audit_cohort_pending(tmp_path: Path) -> None:
    bundle, stream, oracle = make_batch(tmp_path, count=4)
    rows = read_jsonl(oracle)
    for row in rows:
        row["label_release_sequence"] = 99
    write_jsonl(oracle, rows)
    draft, settings, training = small_policy()
    summary = replay_batch(bundle=bundle, stream=stream, oracle=oracle, output=tmp_path / "out",
                           draft=draft, settings=settings, training_policy=training)
    assert summary["review_samples_resolved"] == 0
    assert summary["review_samples_pending"] == 2
    assert summary["first_retrain_request"] is None


def test_batch_rejects_tampering_labels_and_misaligned_stream(tmp_path: Path) -> None:
    bundle, stream, _ = make_batch(tmp_path)
    events, _ = load_batch_events(bundle, stream)
    assert events[0].prediction.probabilities == {}
    rows = read_jsonl(stream)
    bad = deepcopy(rows)
    bad[0]["label"] = "future"
    write_jsonl(stream, bad)
    with pytest.raises(ValueError, match="only"):
        public_stream(stream)
    write_jsonl(stream, list(reversed(rows)))
    with pytest.raises(ValueError, match="chronological"):
        load_batch_events(bundle, stream)
    write_jsonl(stream, rows)
    with (bundle / "predictions.jsonl").open("a") as handle:
        handle.write('{}\n')
    with pytest.raises(ValueError, match="hash mismatch"):
        load_batch_events(bundle, stream)
