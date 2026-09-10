"""Small live GPU parity check against frozen Kaggle predictions; not an accuracy benchmark."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.inference.batch import load_batch_events
from intent_mlops.inference.modal_gateway import ModalPrototypeGateway


def main():
    bundle = PROJECT_ROOT / "runtime/kaggle/qwen3-stream/qwen3_stream_bundle"
    stream = PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl"
    events, _ = load_batch_events(bundle, stream)
    gateway = ModalPrototypeGateway(PROJECT_ROOT / "configs/modal_v0_manifest.json")
    rows = []
    for event in events[:3]:
        prediction = gateway.predict(event.text)
        rows.append({"event_id": event.event_id, "text": event.text,
                     "prediction": asdict(prediction),
                     "batch_label": event.prediction.predicted_intent,
                     "batch_ood_score": event.ood_score,
                     "label_matches": prediction.predicted_intent == event.prediction.predicted_intent,
                     "ood_delta": abs(prediction.detector_score - event.ood_score)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    report = {"timestamp": datetime.now(UTC).isoformat(), "mode": "live_modal_gpu_smoke",
              "sample_count": len(rows), "oracle_accessed": False,
              "manifest_sha256": gateway.manifest_sha256,
              "passed": all(row["label_matches"] and row["ood_delta"] < .005 for row in rows),
              "samples": rows}
    target = PROJECT_ROOT / "runtime/modal/smoke.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError("Live/batch parity check failed; inspect runtime/modal/smoke.json")


if __name__ == "__main__":
    main()
