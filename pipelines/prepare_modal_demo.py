"""Export verified champion metadata only; never copy the live experiment DB."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import fields
from pathlib import Path

from intent_mlops.domain import ModelMetrics

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "runtime/modal/demo-seed"
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "configs/modal_candidate5_manifest.json").read_text())
    pointer = json.loads((ROOT / "runtime/modal/live/deployment/current.json").read_text())
    assert pointer["model_version"] == manifest["registry_version"] == "5"
    assert pointer["schema_version"] == manifest["schema_version"]
    connection = sqlite3.connect(f"file:{ROOT / 'runtime/mlflow.db'}?mode=ro", uri=True)
    try:
        record = connection.execute(
            "SELECT run_id FROM model_versions WHERE name=? AND version=?",
            ("intent-classifier", 5)).fetchone()
        assert record and record[0] == pointer["run_id"]
        metrics = dict(connection.execute(
            "SELECT key,value FROM latest_metrics WHERE run_uuid=?", (record[0],)))
    finally:
        connection.close()
    model = {"version": "5", "run_id": record[0], "artifact_uri": "modal://intent-candidate5-inference",
             "status": "champion", "metrics": {f.name: metrics[f.name] for f in fields(ModelMetrics)},
             "metadata": {"source_model_version": manifest["model_version"],
                          "schema_version": manifest["schema_version"],
                          "source_registry": "MLflow metadata export; not a live MLflow connection",
                          "evaluation_status": "accepted", "demo_isolated": True}}
    (output / "registry.json").write_text(json.dumps(
        {"next_version": 6, "aliases": {"champion": "5"}, "versions": [model]}, indent=2))
    (output / "deployment").mkdir(exist_ok=True)
    (output / "deployment/current.json").write_text(json.dumps(
        {k: pointer[k] for k in ["model_version", "run_id", "schema_version", "deployed_at"]}
        | {"artifact_uri": model["artifact_uri"], "demo_isolated": True}, indent=2))
    (output / "checkpoint.json").write_text(json.dumps(
        {"kind": "isolated-online-demo", "source_champion": "5",
         "experiment_migrated": False, "experiment_reference_sequence": 3046}, indent=2))
    print(f"Prepared isolated demo seed at {output}; no experiment events copied.")


if __name__ == "__main__":
    main()
