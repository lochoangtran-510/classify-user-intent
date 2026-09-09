from __future__ import annotations

import argparse
import json
from pathlib import Path

from intent_mlops.data import build_clinc_staged_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the CLINC150 90/20/20/20 staged stream")
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "data/raw/clinc150/data_full.json",
    )
    parser.add_argument(
        "--domains",
        type=Path,
        default=PROJECT_ROOT / "data/raw/clinc150/domains.json",
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        default=PROJECT_ROOT / "data/scenarios/clinc_cgid_90_20_20_20_v1.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_clinc_staged_dataset(
        args.source,
        args.domains,
        args.scenario,
        args.output_dir,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
