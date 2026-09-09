"""Create new-intent training rows solely from reviewed production events."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from intent_mlops.data.confirmed import materialize_confirmed_training_rows
from intent_mlops.retraining.evidence import RetrainProtocolError
from intent_mlops.retraining.policy import RetrainDecision


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True, help="Public stream JSONL")
    parser.add_argument("--reviews", type=Path, required=True, help="Resolved ReviewRecord JSONL")
    parser.add_argument("--decision", type=Path, required=True, help="Hashed retrain decision JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output confirmed-new JSONL")
    parser.add_argument("--manifest", type=Path, help="Defaults beside output")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    decision = RetrainDecision.from_dict(_load_json(args.decision))
    result = materialize_confirmed_training_rows(
        public_events=_load_jsonl(args.events),
        review_rows=_load_jsonl(args.reviews),
        retrain_decision=decision,
    )
    output = args.output.resolve()
    manifest = (
        args.manifest.resolve()
        if args.manifest is not None
        else output.with_name(output.stem + ".manifest.json")
    )
    _write_jsonl(output, result.rows)
    _write_json(manifest, result.manifest)
    print(f"Confirmed training rows: {output}")
    print(f"Provenance manifest: {manifest}")
    print(json.dumps(result.manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrainProtocolError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise RetrainProtocolError(f"JSON object expected: {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrainProtocolError(f"invalid JSONL: {path}") from exc
    if not all(isinstance(row, dict) for row in rows):
        raise RetrainProtocolError(f"JSON objects expected: {path}")
    return rows


def _write_jsonl(path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RetrainProtocolError as exc:
        print(str(exc))
        raise SystemExit(2) from exc
