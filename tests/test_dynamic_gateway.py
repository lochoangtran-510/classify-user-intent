"""Tests for DynamicModalGateway hot-reload and safe intent expansion (117 -> 119)."""
from __future__ import annotations

import json
from pathlib import Path

from intent_mlops.config import PROJECT_ROOT
from intent_mlops.deployment.live_promoter import ActiveServingPointer
from intent_mlops.inference.modal_gateway import DynamicModalGateway, ModalPrototypeGateway
from intent_mlops.ops.storage import sha256


def _write_manifest(
    path: Path,
    version: str,
    threshold: float,
    extra_intents: dict[str, str] | None = None,
) -> str:
    base = json.loads(
        (PROJECT_ROOT / "runtime/modal/full-stream-20260928/champion/serving_manifest.json").read_text()
    )
    base["model_version"] = version
    base["schema_version"] = f"schema-{version}"
    base["threshold"] = threshold
    if extra_intents:
        base["intent_to_domain"].update(extra_intents)
    path.write_text(json.dumps(base, sort_keys=True), encoding="utf-8")
    return sha256(path)


def test_dynamic_modal_gateway_hot_reloads_on_pointer_update(tmp_path: Path) -> None:
    m_v6 = tmp_path / "v6_manifest.json"
    _write_manifest(m_v6, "candidate-v6", 0.120858)
    m_v7 = tmp_path / "v7_manifest.json"
    sha_v7 = _write_manifest(
        m_v7,
        "candidate-v7",
        0.115,
        extra_intents={"new_intent_118": "discovered", "new_intent_119": "discovered"},
    )

    def make_fake_gateway(
        manifest_path: Path, app_name: str, timeout: float
    ) -> ModalPrototypeGateway:
        def invoke(text: str) -> dict:
            data = json.loads(manifest_path.read_text())
            return {
                "known_label": "balance",
                "explicit_oos_score": 0.02,
                "ood_score": 0.04,
                "model_version": data["model_version"],
                "schema_version": data["schema_version"],
                "manifest_sha256": sha256(manifest_path),
                "threshold": data["threshold"],
                "server_latency_ms": 120.0,
                "cold_start": False,
                "prediction_source": "live_modal_gpu",
            }

        return ModalPrototypeGateway(manifest_path, app_name, invoke=invoke, timeout_seconds=timeout)

    pointer_path = tmp_path / "active-serving.json"
    initial = make_fake_gateway(m_v6, "intent-auto-v6", 300.0)
    dyn = DynamicModalGateway(initial, pointer_path, gateway_factory=make_fake_gateway)

    # Before pointer exists: serves v6
    r1 = dyn.predict("show balance")
    assert r1.model_version == "candidate-v6"
    assert dyn.ood_threshold == 0.120858

    # Promote v7 atomically -> DynamicModalGateway hot-reloads without restart
    ActiveServingPointer(pointer_path).promote(
        model_version="candidate-v7",
        schema_version="schema-candidate-v7",
        modal_app="intent-auto-v7",
        serving_manifest=m_v7,
        serving_manifest_sha256=sha_v7,
        ood_threshold=0.115,
        run_id="run-v7",
    )
    r2 = dyn.predict("show balance")
    assert r2.model_version == "candidate-v7"
    assert dyn.app_name == "intent-auto-v7"
    assert dyn.ood_threshold == 0.115
    assert "new_intent_118" in dyn.manifest["intent_to_domain"]
