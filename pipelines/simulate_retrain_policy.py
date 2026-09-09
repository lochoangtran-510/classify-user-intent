"""Run task-free Stage-1 retrain-policy sensitivity locally without a GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.retraining.simulation import (
    build_episode_grid,
    generate_episode,
    pareto_front,
    sample_policy_selections,
    simulate_episode,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "retrain_policy_stage1.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "runtime" / "retraining" / "task_free_sensitivity.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate task-free retrain triggers on CPU and emit a Pareto shortlist."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-policy-candidates", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-only", type=Path,
                        help="Simulate one explicit development selection without sampling a grid")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    draft = _load_yaml(args.config)
    episodes = build_episode_grid(draft["simulation"])
    selections = sample_policy_selections(
        draft["sensitivity"], limit=args.max_policy_candidates, seed=args.seed
    )
    if args.selection_only:
        from intent_mlops.retraining.policy import DevelopmentRetrainPolicy

        selected = _load_yaml(args.selection_only)["selected"]
        DevelopmentRetrainPolicy(draft, selected)
        selections = [selected]
    # Every policy sees the exact same generated episode. Generating once per
    # episode also keeps the full default sensitivity run practical on a laptop.
    results = []
    for episode in episodes:
        events = generate_episode(episode)
        results.extend(
            simulate_episode(draft, selection, episode, events=events)
            for selection in selections
        )
    report: dict[str, Any] = {
        "report_version": "2.0",
        "development_protocol": draft["development_protocol"],
        "task_boundary_visible_to_controller": False,
        "episode_count": len(episodes),
        "policy_candidate_count": len(selections),
        "pareto_front": pareto_front(results),
        "observations": [result.to_sensitivity_row() for result in results],
    }
    report["report_sha256"] = canonical_sha256(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Task-free sensitivity report: {args.output.resolve()}")
    print(f"episodes={len(episodes)} policy_candidates={len(selections)}")
    print(f"pareto_candidates={len(report['pareto_front'])}")
    return 0


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML mapping expected: {path}")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
