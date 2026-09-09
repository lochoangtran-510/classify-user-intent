"""Compare review budgets and sample readiness using the same frozen Stage-1 GPU batch."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml

from intent_mlops.simulation.batch_replay import write_json
from pipelines.run_kaggle_qwen3_v0_eval import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runtime/experiments/stream-readiness")
    args = parser.parse_args()
    base = yaml.safe_load((PROJECT_ROOT / "configs/stream_development.yaml").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for budget in (50, 100):
        for minimum in (5, 10, 20):
            name = f"review{budget}-n{minimum}"
            settings = copy.deepcopy(base)
            settings["selected"].update(review_budget_per_window=budget,
                                        min_train_samples_per_new_intent=minimum)
            settings_path = args.output / f"{name}.yaml"
            output = args.output / name
            if (output / "summary.json").exists():
                if yaml.safe_load(settings_path.read_text()) != settings:
                    raise ValueError(f"Existing settings changed for {name}")
            else:
                settings_path.write_text(yaml.safe_dump(settings))
                subprocess.run([
                    sys.executable, "-m", "pipelines.replay_qwen3_batch", "--settings", str(settings_path),
                    "--output", str(output), "--candidate-version", f"qwen3-v1-{name}",
                ], check=True, stdout=subprocess.DEVNULL)
            summary = json.loads((output / "summary.json").read_text())
            first = summary["first_retrain_request"]
            facts = first["decision"]["facts"] if first else {}
            rows.append({
                "review_budget_per_window": budget, "min_train_samples_per_new_intent": minimum,
                "trigger_at_sequence": first["at_sequence"] if first else None,
                "events_processed": summary["events_processed"],
                "reviews_selected": summary["review_samples_selected"],
                "reviews_resolved": summary["review_samples_resolved"],
                "reviews_pending": summary["review_samples_pending"],
                "ready_intents_at_trigger": facts.get("ready_new_intents"),
                "new_train_samples_at_trigger": facts.get("ready_new_samples"),
                "source_summary": str(output / "summary.json"),
                "stream_manifest_sha256": summary["stream_manifest_sha256"],
                "oracle_sha256": summary["oracle_sha256"],
            })
    if len({(row["stream_manifest_sha256"], row["oracle_sha256"]) for row in rows}) != 1:
        raise ValueError("Readiness experiments used different stream evidence")
    report = {"evaluation_mode": "development", "policy_frozen": False,
              "prediction_source": "frozen_gpu_batch", "additional_gpu_jobs": 0,
              "interpretation": "First-trigger readiness only; no candidate accuracy measured by this sweep.",
              "variants": rows}
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
