"""Summarize actual human sessions; an empty directory yields no invented timings."""

import argparse
import json
from pathlib import Path

from intent_mlops.inference.batch import read_jsonl
from intent_mlops.retraining.review_pilot import load_tasks, summarize_reviews


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new measurement output file")
    tasks, _, digest = load_tasks(args.directory)
    records = [
        r for p in sorted((args.directory / "sessions").glob("*.jsonl")) for r in read_jsonl(p)
    ]
    summary = summarize_reviews(
        tasks, read_jsonl(args.directory / "reference_labels.jsonl"), records, digest
    )
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
