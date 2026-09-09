from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from intent_mlops.simulation import replay_stream


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_replay_sends_text_only_and_releases_delayed_review(tmp_path: Path) -> None:
    stream_path = tmp_path / "stream.jsonl"
    oracle_path = tmp_path / "oracle.jsonl"
    output_dir = tmp_path / "output"
    stream = [
        {
            "event_id": f"evt_{index:06d}",
            "timestamp": f"2026-09-01T08:00:0{index}+07:00",
            "text": f"request {index}",
        }
        for index in range(1, 4)
    ]
    oracle = [
        {
            "event_id": f"evt_{index:06d}",
            "benchmark_stage": "stage1",
            "benchmark_phase": "stable",
            "arrival_sequence": index,
            "label_release_sequence": index + 2,
            "true_intent": f"intent_{index}",
            "intent_status": "known",
            "origin_stage": "stage0",
            "domain": "test",
            "source_sample_id": f"source_{index}",
        }
        for index in range(1, 4)
    ]
    _write_jsonl(stream_path, stream)
    _write_jsonl(oracle_path, oracle)
    predict_payloads: list[dict[str, Any]] = []
    completed_reviews: list[dict[str, Any]] = []

    def fake_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        if url.endswith("/predict"):
            predict_payloads.append(payload)
            index = len(predict_payloads)
            return {
                "event_id": f"api_{index}",
                "intent": "mock",
                "ood": index == 1,
                "confidence": 0.5,
            }
        if "/reviews/" in url:
            completed_reviews.append(payload)
            return {"status": "REVIEWED"}
        if url.endswith("/monitoring/run"):
            return {"metrics": {"sample_count": len(predict_payloads)}}
        raise AssertionError(url)

    summary = replay_stream(
        stream_path,
        oracle_path,
        output_dir,
        fake_post,
        "http://test",
        stage="stage1",
        speed=0,
        monitor_every=1,
    )

    assert predict_payloads == [
        {"text": "request 1"},
        {"text": "request 2"},
        {"text": "request 3"},
    ]
    assert completed_reviews == [{"label": "intent_1"}]
    assert summary["events_sent"] == 3
    assert summary["labels_released"] == 1
    assert summary["labels_still_delayed"] == 2
    assert summary["monitoring_runs"] == 3
