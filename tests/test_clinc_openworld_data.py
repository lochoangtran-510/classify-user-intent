from __future__ import annotations

from pathlib import Path

from intent_mlops.data import build_clinc_openworld_dataset, validate_clinc_openworld_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "data/raw/clinc150/data_full.json"
DOMAINS = PROJECT_ROOT / "data/raw/clinc150/domains.json"
SCENARIO = PROJECT_ROOT / "data/scenarios/clinc_openworld_v1.json"


def test_build_and_validate_openworld_protocol(tmp_path: Path) -> None:
    manifest = build_clinc_openworld_dataset(SOURCE, DOMAINS, SCENARIO, tmp_path)

    assert manifest["intent_counts"] == {
        "initial": 120,
        "emerging": 20,
        "future_unseen": 10,
    }
    assert manifest["sample_counts"] == {
        "initial_train": 9_680,
        "stream_pre": 2_610,
        "stream_post": 2_810,
        "official_validation_untouched": 3_100,
        "official_test_untouched": 5_500,
    }

    report = validate_clinc_openworld_dataset(SOURCE, DOMAINS, SCENARIO, tmp_path)
    assert report["status"] == "DATA PROTOCOL READY"


def test_build_is_reproducible(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    first_manifest = build_clinc_openworld_dataset(SOURCE, DOMAINS, SCENARIO, first)
    second_manifest = build_clinc_openworld_dataset(SOURCE, DOMAINS, SCENARIO, second)

    assert first_manifest["artifact_sha256"] == second_manifest["artifact_sha256"]
