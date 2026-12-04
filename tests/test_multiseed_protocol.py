"""Regression tests for multi-seed CLINC datasets and vectorized G1-G5 gate parity."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from intent_mlops.evaluation.promotion import PromotionEvidence
from pipelines.run_sentence_encoder_continual import _fast_evaluate_promotion_evidence

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_multiseed_datasets_have_distinct_intent_orders() -> None:
    stage0_sets = []
    stage1_sets = []
    for seed in (42, 43, 44, 45, 46):
        directory = (
            PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
            if seed == 42
            else PROJECT_ROOT / f"data/processed/clinc_cgid_90_20_20_20_seed{seed}"
        )
        registry_path = directory / "label_registry.json"
        if not registry_path.is_file():
            pytest.skip(f"Local multi-seed dataset not generated: {registry_path}")
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        s0 = frozenset(registry["known_intents_after_stage"]["stage0"])
        s1 = frozenset(registry["known_intents_after_stage"]["stage1"]) - s0
        assert len(s0) == 90
        assert len(s1) == 20
        stage0_sets.append(s0)
        stage1_sets.append(s1)
    assert len(set(stage0_sets)) == 5
    assert len(set(stage1_sets)) == 5


def test_fast_g1_g5_matches_reference_decision_4798() -> None:
    ev_dir = (
        PROJECT_ROOT
        / "runtime/modal/full-stream-20260928/remote/decisions/d4d8dcfb3d904489a630eb9386be7219/promotion/evidence"
    )
    ref_path = PROJECT_ROOT / "runtime/modal/full-stream-20260928/decision-4798.json"
    if not ev_dir.is_dir() or not ref_path.is_file():
        return
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    limits = json.loads(
        (PROJECT_ROOT / "configs/full_stream_continuation_lock.json").read_text(encoding="utf-8")
    )["protocol"]["promotion"]["limits"]
    fast = _fast_evaluate_promotion_evidence(PromotionEvidence.load(ev_dir), limits)
    assert fast["accepted"] == ref["accepted"]
    assert fast["reasons"] == ref["reasons"]
    ref_est = ref["estimates"]
    assert abs(fast["estimates"]["old"]["delta_macro_f1"]["lower"] - ref_est["old"]["delta_macro_f1"]["lower"]) < 1e-12
    assert abs(fast["estimates"]["new"]["candidate_macro_f1"]["lower"] - ref_est["new"]["candidate_macro_f1"]["lower"]) < 1e-12
    assert abs(fast["estimates"]["ood"]["delta_f1"]["lower"] - ref_est["ood"]["delta_f1"]["lower"]) < 1e-12
    assert abs(fast["estimates"]["ood"]["candidate_known_fpr_upper"] - ref_est["ood"]["candidate_known_fpr_upper"]) < 1e-12


def test_prepared_kaggle_continual_payload_unpacks_and_verifies() -> None:
    script = PROJECT_ROOT / "runtime/kaggle/prepared-qwen3-continual-6000-seed43/qwen3_multiseed_continual.py"
    if not script.is_file():
        return
    spec = importlib.util.spec_from_file_location("qwen3_ms_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data = mod._unpack_data()
    assert len(data["initial_train"]) == 7225
    assert len(data["stream"]) == 6000
    assert len(data["oracle"]) == 6000
    assert len(data["validation_pool"]) == 3100
    assert len(data["test_pool"]) == 5500
