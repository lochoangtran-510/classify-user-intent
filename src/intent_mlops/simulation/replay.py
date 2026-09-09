from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]
PostJson = Callable[[str, JsonObject], JsonObject]


def _read_jsonl(path: Path) -> list[JsonObject]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _append_jsonl(handle: Any, row: JsonObject) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
    handle.write("\n")
    handle.flush()


def replay_stream(
    stream_path: Path,
    oracle_path: Path,
    output_dir: Path,
    post_json: PostJson,
    base_url: str,
    *,
    stage: str | None = "stage1",
    speed: float = 0.0,
    monitor_every: int = 1,
    limit: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> JsonObject:
    """Replay events one by one; API receives text only and labels arrive later."""
    if speed < 0:
        raise ValueError("speed must be zero (instant) or positive")
    if monitor_every < 1:
        raise ValueError("monitor_every must be at least one")
    stream = _read_jsonl(stream_path)
    oracle = _read_jsonl(oracle_path)
    if len(stream) != len(oracle):
        raise ValueError("stream/oracle size mismatch")
    paired = list(zip(stream, oracle, strict=True))
    if stage is not None:
        paired = [
            (event, truth) for event, truth in paired if truth.get("benchmark_stage") == stage
        ]
    if limit is not None:
        paired = paired[:limit]
    if not paired:
        raise ValueError("no events matched the replay selection")

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    labels_path = output_dir / "released_labels.jsonl"
    monitoring_path = output_dir / "monitoring.jsonl"
    pending: list[tuple[JsonObject, JsonObject]] = []
    released = 0
    monitoring_runs = 0
    previous_timestamp: datetime | None = None
    started = time.perf_counter()
    normalized_base_url = base_url.rstrip("/")

    with (
        predictions_path.open("w", encoding="utf-8") as predictions_handle,
        labels_path.open("w", encoding="utf-8") as labels_handle,
        monitoring_path.open("w", encoding="utf-8") as monitoring_handle,
    ):
        for processed, (event, truth) in enumerate(paired, start=1):
            timestamp = datetime.fromisoformat(event["timestamp"])
            if speed > 0 and previous_timestamp is not None:
                sleep(max(0.0, (timestamp - previous_timestamp).total_seconds()) / speed)
            previous_timestamp = timestamp

            # This is the production boundary: only request text is sent.
            response = post_json(f"{normalized_base_url}/predict", {"text": event["text"]})
            _append_jsonl(
                predictions_handle,
                {
                    "stream_event_id": event["event_id"],
                    "simulated_timestamp": event["timestamp"],
                    "benchmark_stage": truth.get("benchmark_stage"),
                    "benchmark_phase": truth.get("benchmark_phase"),
                    "api_response": response,
                },
            )
            pending.append((truth, response))

            current_sequence = truth["arrival_sequence"]
            still_pending: list[tuple[JsonObject, JsonObject]] = []
            for pending_truth, pending_prediction in pending:
                if pending_truth["label_release_sequence"] <= current_sequence:
                    review_update = None
                    if pending_prediction["ood"]:
                        review_update = post_json(
                            f"{normalized_base_url}/reviews/{pending_prediction['event_id']}/complete",
                            {"label": pending_truth["true_intent"]},
                        )
                    _append_jsonl(
                        labels_handle,
                        {
                            **pending_truth,
                            "released_at_sequence": current_sequence,
                            "released_at_stream_event_id": event["event_id"],
                            "predicted_intent": pending_prediction["intent"],
                            "prediction_was_ood": pending_prediction["ood"],
                            "confidence": pending_prediction["confidence"],
                            "api_event_id": pending_prediction["event_id"],
                            "review_update": review_update,
                        },
                    )
                    released += 1
                else:
                    still_pending.append((pending_truth, pending_prediction))
            pending = still_pending

            if processed % monitor_every == 0:
                monitoring = post_json(f"{normalized_base_url}/monitoring/run", {})
                _append_jsonl(
                    monitoring_handle,
                    {
                        "after_stream_event_id": event["event_id"],
                        "after_sequence": current_sequence,
                        "benchmark_stage": truth.get("benchmark_stage"),
                        "benchmark_phase": truth.get("benchmark_phase"),
                        "monitoring": monitoring,
                    },
                )
                monitoring_runs += 1

    summary = {
        "status": "REPLAY COMPLETE",
        "stage": stage or "all",
        "events_sent": len(paired),
        "labels_released": released,
        "labels_still_delayed": len(pending),
        "monitoring_runs": monitoring_runs,
        "speed": speed,
        "wall_time_seconds": round(time.perf_counter() - started, 6),
        "outputs": {
            "predictions": str(predictions_path),
            "released_labels": str(labels_path),
            "monitoring": str(monitoring_path),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
