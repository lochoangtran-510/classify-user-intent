"""Build a task-free continual QLoRA input snapshot from confirmed labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = PROJECT_ROOT / "configs" / "training_policy_stage1.yaml"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion-schema", type=Path, required=True)
    parser.add_argument("--parent-model", type=Path, required=True)
    parser.add_argument("--confirmed-new", type=Path, required=True)
    parser.add_argument("--old-training", type=Path, required=True)
    parser.add_argument("--validation-pool", type=Path, required=True)
    parser.add_argument("--training-policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-version", required=True)
    parser.add_argument("--data-version", required=True)
    parser.add_argument("--schema-version", required=True)
    parser.add_argument("--n-min", type=int, default=10)
    parser.add_argument("--total-min", type=int, default=50)
    parser.add_argument(
        "--replay-per-old-intent",
        default="10",
        help="0/5/10/20 or 'full'",
    )
    parser.add_argument("--replay-oos-samples", type=int, default=25)
    parser.add_argument("--min-new-validation", type=int, default=10)
    parser.add_argument("--lineage-database", type=Path, help="Record exact review membership in this application DB")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    replay = None if args.replay_per_old_intent == "full" else int(args.replay_per_old_intent)
    repository = None
    if args.lineage_database:
        from intent_mlops.db.repository import SQLiteRepository
        repository = SQLiteRepository(args.lineage_database)
        repository.initialize()
    manifest = build_continual_training_snapshot(
        repository=repository,
        output_dir=args.output,
        champion_schema=_load_json(args.champion_schema),
        parent_model=_load_json(args.parent_model),
        confirmed_new_rows=_load_jsonl(args.confirmed_new),
        old_training_rows=_load_jsonl(args.old_training),
        validation_pool=_load_jsonl(args.validation_pool),
        training_policy=_load_yaml(args.training_policy),
        config=SnapshotConfig(
            candidate_version=args.candidate_version,
            data_version=args.data_version,
            schema_version=args.schema_version,
            min_train_samples_per_new_intent=args.n_min,
            min_total_new_train_samples=args.total_min,
            replay_per_old_intent=replay,
            replay_oos_samples=args.replay_oos_samples,
            min_validation_samples_per_new_intent=args.min_new_validation,
            seed=args.seed,
        ),
    )
    print(f"Continual training snapshot: {args.output.resolve()}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON object expected: {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not all(isinstance(row, dict) for row in rows):
        raise TypeError(f"JSON objects expected: {path}")
    return rows


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML mapping expected: {path}")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
