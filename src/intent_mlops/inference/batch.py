"""Strict boundary between GPU inference artifacts and the local controller."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from intent_mlops.domain import PredictionEvent, PredictionResult


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def public_stream(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    rows = read_jsonl(path)
    if limit is not None and limit < 1:
        raise ValueError("stream limit must be positive")
    rows = rows[:limit]
    ids = set()
    for row in rows:
        if set(row) != {"event_id", "text", "timestamp"}:
            raise ValueError("public stream must contain only event_id, text and timestamp")
        if any(not isinstance(value, str) or not value.strip() for value in row.values()):
            raise ValueError("public stream fields must be non-empty strings")
        if row["event_id"] in ids:
            raise ValueError("duplicate stream event ID")
        ids.add(row["event_id"])
    if not rows:
        raise ValueError("empty public stream")
    return rows


def load_batch_events(bundle: Path, stream: Path) -> tuple[list[PredictionEvent], dict]:
    manifest = json.loads((bundle / "stream_manifest.json").read_text())
    if manifest.get("training_performed") is not False or manifest.get("gradient_updates") != 0:
        raise ValueError("stream inference must use frozen weights")
    if manifest.get("threshold_recalibrated") is not False:
        raise ValueError("stream inference cannot tune the OOD threshold")
    if manifest.get("oracle_accessed") is not False:
        raise ValueError("GPU inference must not access oracle labels")
    if manifest.get("confidence_kind") != "known_scope_probability":
        raise ValueError("unsupported confidence semantics")
    for name, expected in manifest["artifact_sha256"].items():
        if Path(name).name != name or sha256_file(bundle / name) != expected:
            raise ValueError(f"batch artifact hash mismatch: {name}")
    required = {"predictions.jsonl", "public_stream.jsonl", "threshold.json", "label_schema.json"}
    if not required <= set(manifest["artifact_sha256"]):
        raise ValueError("batch manifest is missing required artifact hashes")
    public = public_stream(bundle / "public_stream.jsonl")
    if public != public_stream(stream, len(public)):
        raise ValueError("batch inputs do not match the chronological public stream prefix")
    rows = read_jsonl(bundle / "predictions.jsonl")
    if len(rows) != len(public) or len(rows) != manifest["sample_count"]:
        raise ValueError("batch prediction count mismatch")
    schema = json.loads((bundle / "label_schema.json").read_text())
    labels = {item["name"] for item in schema["intents"]}
    if schema["schema_version"] != manifest["schema_version"]:
        raise ValueError("batch schema mismatch")
    frozen = json.loads((bundle / "threshold.json").read_text())
    threshold = float(frozen["threshold"])
    if not math.isfinite(threshold) or frozen["detector_name"] != "prototype_cosine_distance":
        raise ValueError("expected a frozen prototype threshold")
    events = []
    for source, row in zip(public, rows, strict=True):
        if set(row) != {"event_id", "known_label", "explicit_oos_score", "ood_score"}:
            raise ValueError("batch prediction contains unexpected fields")
        if row["event_id"] != source["event_id"] or row["known_label"] not in labels:
            raise ValueError("batch prediction ID or known label mismatch")
        score = float(row["ood_score"])
        probability = float(row["explicit_oos_score"])
        if not math.isfinite(score) or not 0 <= score <= 2:
            raise ValueError("invalid prototype distance")
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("invalid OOS probability")
        events.append(PredictionEvent(
            event_id=source["event_id"], timestamp=source["timestamp"], text=source["text"],
            prediction=PredictionResult(
                predicted_domain=manifest["intent_to_domain"][row["known_label"]],
                predicted_intent=row["known_label"], confidence=1.0 - probability,
                probabilities={}, model_version=manifest["model_version"],
                schema_version=manifest["schema_version"],
            ),
            ood_score=score, is_ood=score >= threshold, review_status="NOT_SELECTED",
        ))
    return events, manifest
