"""One-shot, paired Stage-1 candidate evaluation with a frozen input plan."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from intent_mlops.inference.batch import read_jsonl, sha256_file
from intent_mlops.simulation.batch_replay import write_json
from intent_mlops.training.contracts import ContinualTrainingOutputContract, TrainingOutputContract
from pipelines.run_kaggle_qwen3_stream import DEFAULT_DETECTOR, DEFAULT_STREAM
from pipelines.run_kaggle_qwen3_v0_eval import (
    CONFIG_SENTINEL,
    DEFAULT_PARENT_BUNDLE,
    DEFAULT_PROTOTYPE_CONFIG,
    PROJECT_ROOT,
    TEMPLATE_DIR,
    _find_kaggle_cli,
)


def _encode(value: object) -> str:
    return base64.b64encode(zlib.compress(json.dumps(value, ensure_ascii=False).encode())).decode()


def prepare_job(*, destination: Path, snapshot: Path, candidate: Path,
                owner: str, candidate_kernel: str, slug: str, protocol_lock: Path | None = None,
                parent_bundle: Path = DEFAULT_PARENT_BUNDLE, parent_kernel: str | None = None,
                detector_bundle: Path = DEFAULT_DETECTOR,
                detector_kernel: str | None = None, active_transition: dict | None = None) -> Path:
    locked = None
    if protocol_lock is not None:
        from intent_mlops.simulation.continuation import load_lock

        locked = load_lock(protocol_lock, PROJECT_ROOT)
        if destination.exists() and any(destination.iterdir()):
            raise ValueError("Locked evaluation output must be a new directory")
    _, candidate_manifest = ContinualTrainingOutputContract().validate(candidate)
    parent_kernel = parent_kernel or f"{owner}/qwen3-4b-qlora-v0-90"
    detector_kernel = detector_kernel or f"{owner}/qwen3-4b-v0-prototype-ood"
    metadata = json.loads((parent_bundle / "training_manifest.json").read_text())
    contract = (ContinualTrainingOutputContract()
                if "initialized_from_champion_adapter" in metadata else TrainingOutputContract())
    _, parent_manifest = contract.validate(parent_bundle)
    data_manifest = json.loads((snapshot / "promotion_data_manifest.json").read_text())
    if data_manifest["candidate_version"] != candidate_manifest["model_version"]:
        raise ValueError("Candidate does not match snapshot")
    if candidate_manifest["parent_adapter_sha256"] != sha256_file(
        parent_bundle / "adapter/adapter_model.safetensors"
    ):
        raise ValueError("Candidate was trained from a different champion adapter")
    if data_manifest["champion_version"] != parent_manifest["model_version"]:
        raise ValueError("Snapshot and evaluation champion differ")
    for name, expected in data_manifest["artifact_sha256"].items():
        if sha256_file(snapshot / name) != expected:
            raise ValueError("Snapshot was modified after training")
    old = set(data_manifest["old_intents"])
    new = set(data_manifest["new_intents"])
    registry = json.loads(DEFAULT_STREAM.with_name("label_registry.json").read_text())
    stage1 = set(registry["known_intents_after_stage"]["stage1"])
    scope_key = locked['protocol'].get('evaluation', {}).get('registry_key', 'stage2') if locked else 'stage1'
    evaluation_labels = set(registry["known_intents_after_stage"][scope_key])
    if not old | new <= evaluation_labels:
        raise ValueError("Development evaluation cannot include labels beyond its locked scope")
    parent_rows = read_jsonl(DEFAULT_STREAM.with_name("initial_train_stage0.jsonl"))
    if locked and locked["protocol"].get("champion_transition"):
        transition = active_transition or locked["protocol"]["champion_transition"]
        if parent_manifest["model_version"] != transition["model_version"]:
            raise ValueError("Parent model differs from locked champion transition")
        serving = json.loads((PROJECT_ROOT / transition["serving_manifest"]).read_text())
        for name, digest in serving["artifact_sha256"].items():
            bundle = parent_bundle if name.startswith("adapter/") or name == "label_schema.json" else detector_bundle
            if sha256_file(bundle / name) != digest:
                raise ValueError(f"Locked champion artifact mismatch: {name}")
        if active_transition:
            parent_rows = read_jsonl(PROJECT_ROOT / transition['replay_pool'])
        else:
            parent_rows += read_jsonl(PROJECT_ROOT / locked["protocol"]["continuation"]["source_session"]
                                     / "snapshot/train.jsonl")
    future = evaluation_labels - old - new
    grouped = defaultdict(list)
    for row in read_jsonl(DEFAULT_STREAM.with_name("test_pool.jsonl")):
        if row["label"] in evaluation_labels | {"oos"}:
            grouped[row["label"]].append(row)
    test = []
    for label, rows in sorted(grouped.items()):
        for index, row in enumerate(sorted(rows, key=lambda item: item["sample_id"])):
            group = "old" if label in old and index < 15 else "new" if label in new else "ood"
            test.append({**row, "evaluation_slice": group,
                         "reference_is_ood": label in future or label == "oos"})
    # All variants inherit V0, including R0: exclude the whole parent's training set,
    # not only whichever old samples happened to be drawn into this replay buffer.
    training = parent_rows + [
        row for name in ("train.jsonl", "replay.jsonl") for row in read_jsonl(snapshot / name)
    ]
    train_ids = {row.get("sample_id", row.get("source_sample_id")) for row in training}
    train_texts = {row["text"].strip().casefold() for row in training}
    original_test_count = len(test)
    test = [row for row in test if row["sample_id"] not in train_ids
            and row["text"].strip().casefold() not in train_texts]
    validation_pool = read_jsonl(DEFAULT_STREAM.with_name("validation_pool.jsonl"))
    serving = [row for row in validation_pool if row["label"] in old][:40]
    prototype_old = [row for row in parent_rows if row["label"] in old]
    scripts = {}
    plans = {}
    for role, bundle, model_manifest, kernel in (
        ("champion", parent_bundle, parent_manifest, parent_kernel),
        ("candidate", candidate, candidate_manifest, candidate_kernel),
    ):
        schema = json.loads((bundle / "label_schema.json").read_text())
        known = [row["name"] for row in schema["intents"]]
        prototypes = prototype_old + (read_jsonl(snapshot / "train.jsonl") if role == "candidate" else [])
        validation = [row for row in validation_pool if row["label"] in set(known) | {"oos"}]

        def convert(rows: list[dict], allowed: frozenset = frozenset(known)) -> list[dict]:
            return [{**row, "source_sample_id": row["sample_id"], "original_label": row["label"],
                     "expected_label": row["label"] if row["label"] in allowed else "oos",
                     "category": "known" if row["label"] in allowed else
                     "true_oos" if row["label"] == "oos" else "future_intent"} for row in rows]

        files = {name: "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
                 for name, rows in (("validation.jsonl", convert(validation)),
                                    ("test.jsonl", convert(test)),
                                    ("prototype_train.jsonl", prototypes),
                                    ("serving.jsonl", serving))}
        config = yaml.safe_load(DEFAULT_PROTOTYPE_CONFIG.read_text())
        config.update({
            "mode": "promotion_evaluation", "role": role, "evaluation_inputs": _encode(files),
            "evaluation_input_sha256": {name: hashlib.sha256(content.encode()).hexdigest()
                                        for name, content in files.items()},
            "validation_samples": len(validation), "test_samples": len(test),
            "prototype_counts": dict(Counter(row["label"] for row in prototypes)),
            "run": {"run_id": f"{model_manifest['model_version']}-paired-eval",
                    "model_version": model_manifest["model_version"], "stage": "development",
                    "evaluation_version": f"{model_manifest['model_version']}-paired-v1"},
            "parent_artifact": {
                "kernel_ref": kernel, "model_version": model_manifest["model_version"],
                "base_model": model_manifest["base_model"],
                "base_model_revision": model_manifest["base_model_resolved_revision"],
                "manifest_sha256": sha256_file(bundle / "training_manifest.json"),
                "adapter_config_sha256": sha256_file(bundle / "adapter/adapter_config.json"),
                "adapter_model_sha256": sha256_file(bundle / "adapter/adapter_model.safetensors"),
                "label_schema_sha256": sha256_file(bundle / "label_schema.json"),
            },
            "data": {"known_intents": known, "schema_version": schema["schema_version"],
                     "source_sha256": {"test_pool": sha256_file(DEFAULT_STREAM.with_name("test_pool.jsonl"))},
                     "stage0_train_sha256": sha256_file(DEFAULT_STREAM.with_name("initial_train_stage0.jsonl"))},
            "frozen_detector": {"artifact_sha256": {name: sha256_file(detector_bundle / name)
                for name in ("prototype_detector.safetensors", "prototype_labels.json", "threshold.json")}},
        })
        if locked and role == "candidate":
            from intent_mlops.retraining.pseudo_unknown import stable_order

            ids = []
            for label in sorted(known):
                group = [r["sample_id"] for r in validation if r["label"] == label]
                ids.extend(stable_order(group, f"42:rows:{label}")[:len(group) // 2])
            config["known_budget_calibration"] = {
                "alpha": locked["protocol"]["candidate_calibration"]["alpha"],
                "sample_ids": sorted(ids), "protocol_sha256": locked["protocol_sha256"],
            }
        # Candidate detector architecture is fixed before seeing evaluation results.
        config["detector"]["candidates"] = ["prototype_cosine_distance"]
        source = (TEMPLATE_DIR / "qwen3_v0_eval.py").read_text().replace(
            CONFIG_SENTINEL, json.dumps(config, ensure_ascii=False, sort_keys=True)
        )
        compile(source, f"{role}_evaluation.py", "exec")
        scripts[f"{role}_evaluation.py"] = source
        plans[role] = {key: config[key] for key in ("parent_artifact", "evaluation_input_sha256")}
        if "known_budget_calibration" in config:
            plans[role]["known_budget_calibration"] = config["known_budget_calibration"]
    destination.mkdir(parents=True, exist_ok=True)
    driver = (
        "import base64, json, zlib, subprocess, sys\nfrom pathlib import Path\n"
        f"scripts=json.loads(zlib.decompress(base64.b64decode({ _encode(scripts)!r})))\n"
        "for name, source in scripts.items():\n"
        "    path=Path('/kaggle/working')/name\n"
        "    path.write_text(source, encoding='utf-8')\n"
        "    subprocess.run([sys.executable,str(path)],check=True)\n"
    )
    (destination / "paired_evaluation.py").write_text(driver)
    metadata = json.loads((TEMPLATE_DIR / "kernel-metadata.template.json").read_text())
    metadata.update(id=f"{owner}/{slug}", title=slug.replace("-", " ").title(),
                    code_file="paired_evaluation.py", kernel_sources=[
                        parent_kernel, detector_kernel,
                        candidate_kernel])
    write_json(destination / "kernel-metadata.json", metadata)
    write_json(destination / "promotion_selection.json", yaml.safe_load(
        (PROJECT_ROOT / "configs/promotion_development.yaml").read_text()
    ))
    write_json(destination / "promotion_draft.json", yaml.safe_load(
        (PROJECT_ROOT / "configs/promotion_policy_stage1.yaml").read_text()
    ))
    if locked:
        write_json(destination / "protocol-lock.json", locked)
        write_json(destination / "promotion_selection.json", {"selected": locked["protocol"]["promotion"]["limits"]})
    write_json(destination / "evaluation_plan.json", {
        "evaluation_mode": "development", "candidate_version": candidate_manifest["model_version"],
        "snapshot_manifest": data_manifest, "roles": plans,
        "test_samples": len(test), "old_test_samples_per_intent": 15,
        "new_test_samples_per_intent_maximum": 30, "stage2_stage3_evaluated": bool(locked),
        "evaluation_scope": "through_" + scope_key,
        "stage3_evaluated": False, "independent_confirmation": False,
        "excluded_train_test_text_duplicates": original_test_count - len(test),
    })
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "submit", "status", "download"])
    parser.add_argument("--protocol-lock", type=Path)
    parser.add_argument("--parent-bundle", type=Path, default=DEFAULT_PARENT_BUNDLE)
    parser.add_argument("--parent-kernel")
    parser.add_argument("--detector-bundle", type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument("--detector-kernel")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--slug", default="qwen3-v1-r10-paired-evaluation")
    parser.add_argument("--candidate-kernel", default="trnhongxunlc/qwen3-v1-development-r10")
    parser.add_argument("--candidate", type=Path, default=PROJECT_ROOT / "runtime/kaggle/qwen3-v1-r10/qwen3_continual_bundle")
    parser.add_argument("--snapshot", type=Path, default=PROJECT_ROOT / "runtime/experiments/stream-v1-development/snapshot")
    parser.add_argument("--prepared", type=Path, default=PROJECT_ROOT / "runtime/kaggle/prepared-v1-evaluation")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runtime/kaggle/v1-evaluation")
    args = parser.parse_args()
    if args.action in {"prepare", "submit"}:
        prepare_job(destination=args.prepared, snapshot=args.snapshot, candidate=args.candidate,
                    owner=args.owner, candidate_kernel=args.candidate_kernel, slug=args.slug,
                    protocol_lock=args.protocol_lock, parent_bundle=args.parent_bundle,
                    parent_kernel=args.parent_kernel, detector_bundle=args.detector_bundle,
                    detector_kernel=args.detector_kernel)
    if args.action == "prepare":
        print(args.prepared)
        return
    cli = _find_kaggle_cli()
    ref = f"{args.owner}/{args.slug}"
    if args.action == "submit":
        command = [cli, "kernels", "push", "-p", str(args.prepared), "--accelerator", "NvidiaTeslaT4"]
    elif args.action == "status":
        command = [cli, "kernels", "status", ref]
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        command = [cli, "kernels", "output", ref, "-p", str(args.output)]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
