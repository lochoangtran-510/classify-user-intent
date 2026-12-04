"""Tests for Step 5: Registry + Modal promotion, G5 gate, atomic active-serving.json & auto-rollback."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.deployment.live_promoter import (
    ActiveServingPointer,
    LivePromotionPipeline,
    PromotionError,
)
from intent_mlops.domain import ModelMetrics
from intent_mlops.registry.local import LocalModelRegistry


def _make_manifest(tmp_path: Path, version: str, threshold: float = 0.125) -> tuple[Path, Path]:
    bundle = tmp_path / version
    bundle.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_version": version,
        "schema_version": f"schema-{version}",
        "threshold": threshold,
        "intent_to_domain": {"balance": "banking"},
    }
    manifest_path = bundle / "serving_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return bundle, manifest_path


def test_live_promoter_promotes_and_records_history(tmp_path):
    repo = SQLiteRepository(tmp_path / "app.db")
    repo.initialize()
    registry = LocalModelRegistry(tmp_path / "registry.json")
    pointer = ActiveServingPointer(tmp_path / "models/active-serving.json")

    bundle, manifest_path = _make_manifest(tmp_path, "candidate-v7", threshold=0.118)
    decision_path = tmp_path / "decision.json"
    decision_path.write_text(json.dumps({"accepted": True, "gates": {}}), encoding="utf-8")

    deployed: list[str] = []
    g5_checked: list[str] = []
    promoter = LivePromotionPipeline(
        repository=repo,
        registry=registry,
        serving_pointer=pointer,
        deploy_modal_fn=lambda b, app: deployed.append(app),
        verify_g5_fn=lambda m, app: g5_checked.append(app),
        healthcheck_fn=lambda ptr: True,
    )
    res = promoter.promote_candidate(
        bundle_dir=bundle,
        manifest_path=manifest_path,
        decision_path=decision_path,
        metrics=ModelMetrics(
            macro_f1=0.95, old_intent_f1=0.96, new_intent_f1=0.94,
            harmonic_f1=0.95, ood_auroc=0.97, ood_fpr95=0.04,
            forgetting=0.002, training_time_sec=420.0,
        ),
    )

    assert len(deployed) == 1 and len(g5_checked) == 1
    assert res.modal_app.startswith("intent-auto-")
    assert pointer.read()["model_version"] == "candidate-v7"
    assert pointer.read()["ood_threshold"] == 0.118
    assert registry.get_alias("champion").version == res.registered_model.version

    with repo._connect() as c:
        rows = c.execute("SELECT action, model_version FROM deployment_history").fetchall()
    assert [(r["action"], r["model_version"]) for r in rows] == [("PROMOTED", "candidate-v7")]


def test_live_promoter_auto_rolls_back_on_healthcheck_failure(tmp_path):
    repo = SQLiteRepository(tmp_path / "app.db")
    repo.initialize()
    registry = LocalModelRegistry(tmp_path / "registry.json")
    pointer = ActiveServingPointer(tmp_path / "models/active-serving.json")

    # Seed v6 as current active champion.
    _, v6_manifest = _make_manifest(tmp_path, "candidate-v6", threshold=0.120858)
    pointer.promote(
        model_version="candidate-v6",
        schema_version="schema-v6",
        modal_app="intent-auto-v6",
        serving_manifest=v6_manifest,
        serving_manifest_sha256="abc123",
        ood_threshold=0.120858,
        run_id="run-v6",
    )

    bundle_v7, v7_manifest = _make_manifest(tmp_path, "candidate-v7", threshold=0.119)
    decision_path = tmp_path / "decision.json"
    decision_path.write_text(json.dumps({"accepted": True}), encoding="utf-8")

    promoter = LivePromotionPipeline(
        repository=repo,
        registry=registry,
        serving_pointer=pointer,
        healthcheck_fn=lambda ptr: False,  # Simulate post-cutover healthcheck failure!
    )
    with pytest.raises(PromotionError, match="rolled back"):
        promoter.promote_candidate(
            bundle_dir=bundle_v7,
            manifest_path=v7_manifest,
            decision_path=decision_path,
            metrics=ModelMetrics(
                macro_f1=0.95, old_intent_f1=0.96, new_intent_f1=0.94,
                harmonic_f1=0.95, ood_auroc=0.97, ood_fpr95=0.04,
                forgetting=0.002, training_time_sec=420.0,
            ),
        )

    # Pointer must have automatically rolled back to v6!
    assert pointer.read()["model_version"] == "candidate-v6"
    assert pointer.read()["modal_app"] == "intent-auto-v6"
