"""Inventory observed evaluation exposure and lock the selected development detector."""

import json
from collections import Counter

import pandas as pd
import yaml

from intent_mlops.config import PROJECT_ROOT as ROOT
from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.retraining.pseudo_unknown import budget_threshold
from intent_mlops.simulation.batch_replay import write_json


def main():
    output = ROOT / "runtime/protocols/cluster20-confirmation-v1"
    if output.exists():
        raise ValueError("Protocol already exists; do not overwrite the locked version")
    data = ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
    registry = json.loads((data / "label_registry.json").read_text())
    candidate = ROOT / "runtime/kaggle/qwen3-v1-cluster20-live/qwen3_continual_bundle"
    evaluation = ROOT / "runtime/kaggle/cluster20-evaluation/candidate_evaluation"
    supported = set(json.loads((evaluation / "prototype_labels.json").read_text())["labels"])
    used_ids, used_texts, sources = set(), set(), []
    for path in sorted((ROOT / "runtime/kaggle").rglob("*predictions.parquet")):
        frame = pd.read_parquet(path)
        for key in ("source_sample_id", "sample_id"):
            if key in frame:
                used_ids.update(frame[key].dropna().astype(str))
        if "text" in frame:
            used_texts.update(frame.text.dropna().str.strip().str.casefold())
        sources.append(
            {"path": str(path.relative_to(ROOT)), "rows": len(frame), "sha256": sha256_file(path)}
        )
    # Resolve ID-only prediction artifacts to text before checking cross-ID duplicates.
    pools = {name: read_jsonl(data / name) for name in ("validation_pool.jsonl", "test_pool.jsonl")}
    for rows in pools.values():
        used_texts.update(r["text"].strip().casefold() for r in rows if r["sample_id"] in used_ids)
    training = [data / "initial_train_stage0.jsonl"]
    training += sorted((ROOT / "runtime/kaggle").glob("*/continual_snapshot/*.jsonl"))
    for path in training:
        rows = read_jsonl(path)
        for row in rows:
            used_ids.add(row.get("source_sample_id", row.get("sample_id")))
            used_texts.add(row["text"].strip().casefold())
        sources.append(
            {"path": str(path.relative_to(ROOT)), "rows": len(rows), "sha256": sha256_file(path)}
        )
    counts, residual = {}, {}
    for name, rows in pools.items():
        unmatched = [
            r
            for r in rows
            if r["sample_id"] not in used_ids and r["text"].strip().casefold() not in used_texts
        ]
        counts[name] = {
            "total": len(rows),
            "matched_observed_usage": len(rows) - len(unmatched),
            "unmatched": len(unmatched),
            "unmatched_supported_candidate": sum(r["label"] in supported for r in unmatched),
            "unmatched_true_oos": sum(r["label"] == "oos" for r in unmatched),
            "unmatched_by_origin": dict(
                Counter(
                    registry["intent_to_origin_stage"].get(r["label"], "oos") for r in unmatched
                )
            ),
        }
        residual[name] = [r["sample_id"] for r in unmatched]
    prepared = ROOT / "runtime/kaggle/prepared-pseudo-unknown/plan.json"
    plan = json.loads(prepared.read_text())
    val_path = evaluation / "validation_predictions.parquet"
    assert sha256_file(val_path) == plan["validation_sha256"]
    frame = pd.read_parquet(val_path)
    cal = frame[frame.source_sample_id.isin(plan["calibration_ids"]) & frame.category.eq("known")]
    policy_path = ROOT / "configs/promotion_development.yaml"
    selected = yaml.safe_load(policy_path.read_text())["selected"]
    threshold = budget_threshold(cal.prototype_distance.to_numpy(), 0.03)
    assert selected["known_fpr_budget"] == 0.03 and len(cal) == 1020
    assert not (counts["test_pool.jsonl"]["unmatched"])
    output.mkdir(parents=True)
    write_json(
        output / "exposure_audit.json",
        {
            "scope": "observed local artifacts, conservative evidence not exhaustive access history",
            "pools": counts,
            "sources": sources,
            "unmatched_ids": residual,
            "clean_complete_confirmation_set_available": False,
            "stage23_test_previously_evaluated_by_v0": True,
        },
    )
    lock = {
        "protocol_id": "cluster20-confirmation-v1",
        "status": "detector_locked_evaluation_blocked_no_clean_set",
        "detector_method": "prototype_cosine_distance_known_quantile",
        "alpha": 0.03,
        "threshold": threshold,
        "comparison": ">=",
        "rank_rule": "nextafter(sorted_known[ceil((n+1)*(1-alpha))-1], +inf)",
        "calibration_n": len(cal),
        "calibration_ids": sorted(cal.source_sample_id.tolist()),
        "candidate_version": json.loads((candidate / "training_manifest.json").read_text())[
            "model_version"
        ],
        "artifact_sha256": {
            str(p.relative_to(ROOT)): sha256_file(p)
            for p in (
                candidate / "adapter/adapter_model.safetensors",
                evaluation / "prototype_detector.safetensors",
                evaluation / "prototype_labels.json",
                val_path,
                prepared,
                policy_path,
                ROOT / "configs/promotion_policy_stage1.yaml",
            )
        },
        "promotion_selected": selected,
        "deployment_authorized": False,
        "confirmation_requires": "pre-registered disjoint data covering old/new/true OOS/unlearned intents and serving",
        "stage23_status": "may continue as prospective developmental stream, not pristine confirmatory test",
        "prohibited": [
            "retune on confirmation",
            "reinterpret observed FPR as its upper confidence bound",
            "relabel exposed test as untouched",
            "automatic promotion from this lock",
        ],
    }
    write_json(output / "detector_lock.json", lock)
    write_json(
        output / "lock_manifest.json",
        {n: sha256_file(output / n) for n in ("detector_lock.json", "exposure_audit.json")},
    )
    print(json.dumps({"pools": counts, "threshold": threshold, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
