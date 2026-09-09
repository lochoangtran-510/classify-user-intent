from __future__ import annotations

import json
from pathlib import Path

from intent_mlops.data import build_clinc_staged_dataset, validate_clinc_staged_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "data/raw/clinc150/data_full.json"
DOMAINS = PROJECT_ROOT / "data/raw/clinc150/domains.json"
SCENARIO = PROJECT_ROOT / "data/scenarios/clinc_cgid_90_20_20_20_v1.json"


def test_builds_and_validates_90_20_20_20_protocol(tmp_path: Path) -> None:
    manifest = build_clinc_staged_dataset(SOURCE, DOMAINS, SCENARIO, tmp_path)

    assert manifest["intent_counts"] == {
        "stage0": 90,
        "stage1": 20,
        "stage2": 20,
        "stage3": 20,
    }
    assert manifest["known_intents_after_stage"] == {
        "stage0": 90,
        "stage1": 110,
        "stage2": 130,
        "stage3": 150,
    }
    assert manifest["sample_counts"]["stream"] == 6_000
    report = validate_clinc_staged_dataset(SOURCE, DOMAINS, SCENARIO, tmp_path)
    assert report["status"] == "STAGED DATA PROTOCOL READY"


def test_public_stream_does_not_expose_oracle_fields(tmp_path: Path) -> None:
    build_clinc_staged_dataset(SOURCE, DOMAINS, SCENARIO, tmp_path)
    first_stream = json.loads(
        (tmp_path / "stream.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    first_oracle = json.loads(
        (tmp_path / "oracle.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )

    assert set(first_stream) == {"event_id", "timestamp", "text"}
    assert "true_intent" not in first_stream
    assert first_oracle["benchmark_stage"] == "stage1"
    assert first_oracle["benchmark_phase"] == "stable"
    assert first_oracle["label_release_sequence"] == first_oracle["arrival_sequence"] + 50
