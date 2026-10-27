from __future__ import annotations

import ast
import base64
import importlib.util
import json
import zlib
from pathlib import Path

import pandas as pd
import pytest
import yaml

from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.simulation.batch_replay import write_json
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot
from pipelines.evaluate_continual_candidate import assemble_evidence
from pipelines.run_kaggle_continual_eval import prepare_job
from pipelines.run_kaggle_qwen3_stream import DEFAULT_STREAM
from pipelines.run_kaggle_qwen3_v0_eval import PROJECT_ROOT


def test_paired_plan_renders_without_gpu_and_excludes_later_stages(tmp_path: Path, stage0_bundles) -> None:
    parent_bundle, detector_bundle = stage0_bundles
    schema = json.loads((parent_bundle / "label_schema.json").read_text())
    old = {row["name"] for row in schema["intents"]}
    validation = read_jsonl(DEFAULT_STREAM.with_name("validation_pool.jsonl"))
    registry = json.loads(DEFAULT_STREAM.with_name("label_registry.json").read_text())
    label = min(set(registry["known_intents_after_stage"]["stage1"]) - old)
    snapshot = tmp_path / "snapshot"
    build_continual_training_snapshot(
        output_dir=snapshot, champion_schema=schema, parent_model={"model_version": "qwen3-v0-90"},
        confirmed_new_rows=[{"sample_id": f"fixture-{i}", "text": f"unseen fixture {i}", "label": label}
                            for i in range(5)],
        old_training_rows=read_jsonl(DEFAULT_STREAM.with_name("initial_train_stage0.jsonl")),
        validation_pool=validation,
        training_policy=yaml.safe_load((PROJECT_ROOT / "configs/training_policy_stage1.yaml").read_text()),
        config=SnapshotConfig("fixture-v1", "fixture-data", "fixture-schema", 5, 5, 0),
    )
    candidate = tmp_path / "candidate"
    write_json(candidate / "adapter/adapter_config.json", {"r": 8})
    (candidate / "adapter/adapter_model.safetensors").write_bytes(b"test-fixture-not-a-model")
    (candidate / "predictions.parquet").write_bytes(b"test-fixture")
    (candidate / "label_schema.json").write_bytes((snapshot / "label_schema.json").read_bytes())
    write_json(candidate / "metrics.json", {key: 0.0 for key in (
        "macro_f1", "old_intent_f1", "new_intent_f1", "harmonic_f1", "forgetting", "training_time_sec")})
    parent = json.loads((parent_bundle / "training_manifest.json").read_text())
    write_json(candidate / "training_manifest.json", {
        "base_model": parent["base_model"], "base_model_resolved_revision": parent["base_model_resolved_revision"],
        "parent_model": "qwen3-v0-90", "model_version": "fixture-v1", "data_version": "fixture-data",
        "schema_version": "fixture-schema", "strategy": "QLORA_CONTINUAL", "replay_version": "R0",
        "initialized_from_champion_adapter": True, "promotion_evaluation_performed": False,
        "ood_metrics_status": "pending_frozen_promotion_evaluation", "training_policy_sha256": "fixture",
        "parent_adapter_sha256": sha256_file(parent_bundle / "adapter/adapter_model.safetensors"),
    })
    destination = prepare_job(destination=tmp_path / "job", snapshot=snapshot, candidate=candidate,
                              owner="owner", candidate_kernel="owner/candidate", slug="paired",
                              parent_bundle=parent_bundle, detector_bundle=detector_bundle)
    # Execute only the payload assignment, never the driver that launches GPU workers.
    driver = (destination / "paired_evaluation.py").read_text()
    assignment = next(line for line in driver.splitlines() if line.startswith("scripts="))
    expression = ast.parse(assignment).body[0].value
    encoded = ast.literal_eval(expression.args[0].args[0].args[0])
    scripts = json.loads(zlib.decompress(base64.b64decode(encoded)))
    for name, source in scripts.items():
        path = tmp_path / name
        path.write_text(source)
        spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = module.CONFIG
        inputs = json.loads(zlib.decompress(base64.b64decode(config["evaluation_inputs"])))
        test = [json.loads(line) for line in inputs["test.jsonl"].splitlines()]
        assert {row["original_label"] for row in test} <= set(registry["known_intents_after_stage"]["stage1"]) | {"oos"}
        val = [json.loads(line) for line in inputs["validation.jsonl"].splitlines()]
        assert all(row["category"] != "future_intent" for row in val)
        assert config["validation_samples"] == len(val)
        parent_texts = {row["text"].strip().casefold() for row in read_jsonl(
            DEFAULT_STREAM.with_name("initial_train_stage0.jsonl"))}
        assert not any(row["text"].strip().casefold() in parent_texts for row in test)
        evaluation = tmp_path / "evaluation" / f"{config['role']}_evaluation"
        write_json(evaluation / "resolved_evaluation_config.json", config)
        write_json(evaluation / "evaluation_manifest.json", {
            "parent_artifact": config["parent_artifact"],
            "evaluation_input_sha256": config["evaluation_input_sha256"],
            "training_performed": False, "gradient_updates": 0,
            "threshold_locked_before_test": True, "future_intents_used_for_calibration": False,
            "evaluation_mode": "development", "role": config["role"], "threshold": 0.5,
            "hardware": {"peak_reserved_gb_max_per_gpu": 4.0},
            "serving": {"p95_latency_ms": 100, "model_load_success": True,
                        "api_smoke_test_passed": True, "latency_scope": "test_fixture"},
        })
        pd.DataFrame([{**row, "predicted_label": row["expected_label"],
                       "oos_score": float(row["reference_is_ood"]),
                       "is_ood": row["reference_is_ood"], "is_valid_output": True}
                      for row in test]).to_parquet(evaluation / "test_predictions.parquet")
        if config["role"] == "candidate":
            assert config["prototype_counts"][label] == 5
            module.EVAL_INPUT_DIR = tmp_path / "candidate-inputs"
            module._prepare_evaluation_inputs()
            assert sha256_file(module.EVAL_INPUT_DIR / "test.jsonl") == config["evaluation_input_sha256"]["test.jsonl"]
    assembled = assemble_evidence(tmp_path / "evaluation", destination, tmp_path / "evidence")
    manifest = json.loads((assembled / "manifest.json").read_text())
    assert manifest["evaluated_adapter_sha256"] == sha256_file(candidate / "adapter/adapter_model.safetensors")
    predictions = tmp_path / "evaluation/candidate_evaluation/test_predictions.parquet"
    frame = pd.read_parquet(predictions)
    frame.loc[0, "evaluation_slice"] = "unexpected"
    frame.to_parquet(predictions)
    with pytest.raises(ValueError, match="reference fields differ"):
        assemble_evidence(tmp_path / "evaluation", destination, tmp_path / "invalid-evidence")


@pytest.mark.parametrize('lock_name,scope', [
    ('champion_continuation_lock.json', 'stage2'),
    ('full_stream_continuation_lock.json', 'stage3'),
])
def test_locked_stage2_plan_uses_current_champion_and_all_old_prototypes(tmp_path, lock_name, scope):
    """Real locked input artifacts, fake candidate weights: never invokes a GPU."""
    import shutil

    snapshot = PROJECT_ROOT / 'runtime/modal/champion5/sessions/20260921T015948-09bc12e4/snapshot'
    parent_bundle = PROJECT_ROOT / 'runtime/kaggle/stage2-backlog-20260919/qwen3_continual_bundle'
    if not snapshot.exists():
        pytest.skip('Local locked continuation artifacts unavailable')
    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    (candidate / 'adapter').mkdir()
    shutil.copyfile(parent_bundle / 'adapter/adapter_config.json', candidate / 'adapter/adapter_config.json')
    (candidate / 'adapter/adapter_model.safetensors').write_bytes(b'fixture-not-real-training')
    (candidate / 'predictions.parquet').write_bytes(b'fixture')
    shutil.copyfile(snapshot / 'label_schema.json', candidate / 'label_schema.json')
    shutil.copyfile(parent_bundle / 'metrics.json', candidate / 'metrics.json')
    manifest = json.loads((parent_bundle / 'training_manifest.json').read_text())
    data = json.loads((snapshot / 'promotion_data_manifest.json').read_text())
    manifest.update(model_version=data['candidate_version'],
                    parent_model=data['champion_version'],
                    parent_adapter_sha256=sha256_file(parent_bundle / 'adapter/adapter_model.safetensors'))
    write_json(candidate / 'training_manifest.json', manifest)
    output = prepare_job(destination=tmp_path / 'job', snapshot=snapshot, candidate=candidate,
                         owner='owner', candidate_kernel='owner/candidate', slug='paired',
                         protocol_lock=PROJECT_ROOT / 'configs' / lock_name,
                         parent_bundle=parent_bundle, parent_kernel='owner/real-parent',
                         detector_bundle=PROJECT_ROOT / 'runtime/modal/candidate5',
                         detector_kernel='owner/real-detector')
    plan = json.loads((output / 'evaluation_plan.json').read_text())
    assert plan['evaluation_scope'] == 'through_' + scope
    assert plan['roles']['champion']['parent_artifact']['model_version'] == data['champion_version']
    metadata = json.loads((output / 'kernel-metadata.json').read_text())
    assert metadata['kernel_sources'] == ['owner/real-parent', 'owner/real-detector', 'owner/candidate']
    assignment = next(line for line in (output / 'paired_evaluation.py').read_text().splitlines()
                      if line.startswith('scripts='))
    encoded = ast.literal_eval(ast.parse(assignment).body[0].value.args[0].args[0].args[0])
    scripts = json.loads(zlib.decompress(base64.b64decode(encoded)))
    source = tmp_path / 'candidate_eval.py'
    source.write_text(scripts['candidate_evaluation.py'])
    spec = importlib.util.spec_from_file_location('fixture_stage2_eval', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.CONFIG
    assert len(config['data']['known_intents']) == 112
    assert set(config['prototype_counts']) == set(config['data']['known_intents'])
    inputs = json.loads(zlib.decompress(base64.b64decode(config['evaluation_inputs'])))
    rows = [json.loads(line) for line in inputs['test.jsonl'].splitlines()]
    assert {r['original_label'] for r in rows if r['evaluation_slice'] == 'new'} == set(data['new_intents'])
    registry = json.loads(DEFAULT_STREAM.with_name('label_registry.json').read_text())
    assert {r['original_label'] for r in rows} == set(registry['known_intents_after_stage'][scope]) | {'oos'}
