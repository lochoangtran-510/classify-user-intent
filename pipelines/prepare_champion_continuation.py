"""Lock the next development replay after the verified version-5 promotion; no GPU."""
import json
from copy import deepcopy

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.simulation.batch_replay import write_json, write_jsonl
from intent_mlops.simulation.continuation import load_lock, preflight


def main():
    target = ROOT / "configs/champion_continuation_lock.json"
    if target.exists():
        report = preflight(ROOT, lock_path=target)
        write_json(ROOT / "runtime/modal/champion5/continuation-preflight.json", report)
        print(json.dumps(report, indent=2))
        return
    protocol = deepcopy(load_lock(ROOT / "configs/continual_stage2_lock.json", ROOT)["protocol"])
    source = ROOT / "runtime/modal/live/sessions/20260918T011955-1e8985b1"
    promotion_path = ROOT / "runtime/modal/candidate5-deployment/promotion.json"
    promoted = json.loads(promotion_path.read_text())
    manifest_path = ROOT / "configs/modal_candidate5_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not (promoted["modal_checks_passed"] and promoted["api_smoke_passed"]
            and promoted["model_version"] == manifest["model_version"]
            and promoted["manifest_sha256"] == sha256_file(manifest_path)):
        raise ValueError("Serving promotion evidence mismatch")
    summary = json.loads((source / "summary.json").read_text())
    schema = ROOT / "runtime/modal/candidate5/label_schema.json"
    pool_path = ROOT / "runtime/modal/champion5/replay-pool.jsonl"
    original = ROOT / "data/processed/clinc_cgid_90_20_20_20_v1/initial_train_stage0.jsonl"
    confirmed = read_jsonl(source / "snapshot/train.jsonl")
    if not all(r.get("confirmed_by_review") is True for r in confirmed):
        raise ValueError("Champion additions must have reviewed provenance")
    rows = read_jsonl(original) + confirmed
    ids = [r.get("sample_id", r.get("source_sample_id", r.get("id", r.get("event_id")))) for r in rows]
    if len(ids) != len(set(ids)) or not set(manifest["intent_to_domain"]) <= {r["label"] for r in rows}:
        raise ValueError("Replay pool duplicate IDs or missing champion intent")
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(pool_path, rows)
    protocol["continuation"].update(
        source_session=str(source.relative_to(ROOT)), accumulated_counts=summary["new_intent_counts"],
        last_failed_payload_sha256=summary["first_retrain_request"]["decision"]["retrain_payload_sha256"])
    protocol["champion_transition"] = {
        "model_version": manifest["model_version"], "registry_version": "5",
        "promoted_at": promoted["promoted_at"], "bundle": "runtime/modal/candidate5",
        "serving_manifest": str(manifest_path.relative_to(ROOT)),
        "serving_manifest_sha256": sha256_file(manifest_path),
        "schema": str(schema.relative_to(ROOT)), "replay_pool": str(pool_path.relative_to(ROOT)),
        "parent_model": {"model_version": manifest["model_version"], "registry_version": "5",
                         "adapter_model_sha256": manifest["artifact_sha256"]["adapter/adapter_model.safetensors"]},
        "mixed_windows": "preserve delayed reviews; exclude old/mixed cohorts from champion policy",
        "cooldown": "restart at promotion stream offset; keep global intent ages",
    }
    protocol["execution"] = {"ready_to_replay": True, "stop_sequence_limit": 4000,
                             "training_jobs_launched": 0}
    for path in [promotion_path, manifest_path, schema, pool_path, original,
                 *(source / name for name in ("summary.json", "app.db", "accumulator.json",
                                              "resolved-reviews.jsonl", "review-selection.jsonl",
                                              "monitoring.jsonl", "retrain-decision.json", "snapshot/train.jsonl"))]:
        protocol["source_sha256"][str(path.relative_to(ROOT))] = sha256_file(path)
    write_json(target, {"protocol": protocol, "protocol_sha256": canonical_sha256(protocol)})
    report = preflight(ROOT, lock_path=target)
    write_json(ROOT / "runtime/modal/champion5/continuation-preflight.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
