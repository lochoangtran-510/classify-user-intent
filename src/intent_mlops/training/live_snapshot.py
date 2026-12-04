"""Live snapshot builder & Champion parent artifact verifier over Luma SQLite."""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from intent_mlops.db.repository import SQLiteRepository
from intent_mlops.retraining.evidence import ReviewResult
from intent_mlops.training.contracts import ContractError
from intent_mlops.training.snapshot import SnapshotConfig, build_continual_training_snapshot

REQUIRED_PARENT_FILES = (
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "prototype_detector.safetensors",
    "threshold.json",
    "replay-pool.jsonl",
)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [
        json.loads(line)
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_champion_parent_dir(
    parent_dir: str | Path,
    *,
    expected_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify required Champion artifacts (adapter, prototype detector, threshold, replay pool)."""
    root = Path(parent_dir).resolve()
    missing = [rel for rel in REQUIRED_PARENT_FILES if not (root / rel).is_file()]
    if missing:
        raise ContractError(f"Champion parent dir {root} is missing required files: {', '.join(missing)}")

    checksums = {rel: _sha256_file(root / rel) for rel in REQUIRED_PARENT_FILES}
    if expected_manifest_path is not None:
        manifest = json.loads(Path(expected_manifest_path).read_text(encoding="utf-8"))
        expected_hashes = manifest.get("artifact_sha256", {})
        for rel, actual in checksums.items():
            if rel in expected_hashes and expected_hashes[rel] != actual:
                raise ContractError(f"Checksum mismatch for {rel}: expected {expected_hashes[rel]}, got {actual}")

    replay_rows = _read_jsonl(root / "replay-pool.jsonl")
    replay_counts = Counter(str(row["label"]) for row in replay_rows if "label" in row)
    return {
        "parent_dir": str(root),
        "checksums": checksums,
        "replay_row_count": len(replay_rows),
        "replay_intent_count": len(replay_counts),
    }


def sync_champion_parent_from_kaggle(
    *,
    kaggle_kernel: str,
    target_dir: str | Path,
    replay_pool_source: str | Path | None = None,
    expected_manifest_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Sync Champion v6 artifacts from a Kaggle kernel output into target_dir."""
    dest = Path(target_dir).resolve()
    cmd = ["kaggle", "kernels", "output", kaggle_kernel, "-p", str(dest)]
    if dry_run:
        return {"status": "dry_run", "command": cmd, "target_dir": str(dest)}
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    if replay_pool_source is not None:
        shutil.copy2(Path(replay_pool_source), dest / "replay-pool.jsonl")
    return verify_champion_parent_dir(dest, expected_manifest_path=expected_manifest_path)


@dataclass(frozen=True)
class PartitionedNewIntents:
    train_rows: list[dict[str, Any]]
    validation_rows: list[dict[str, Any]]
    custom_test_rows: list[dict[str, Any]]
    clinc_intents: tuple[str, ...]
    custom_intents: tuple[str, ...]


def partition_new_intent_rows(
    reviewed_rows: list[dict[str, Any]],
    *,
    clinc_validation_pool: list[dict[str, Any]],
    min_train_per_intent: int,
    min_validation_per_intent: int,
    min_custom_test_per_intent: int = 5,
    seed: int = 42,
) -> PartitionedNewIntents:
    """Route CLINC150 new intents to standard val/test pools; stratified-split custom intents."""
    val_counts = Counter(str(r["label"]) for r in clinc_validation_pool if "label" in r)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in reviewed_rows:
        by_label[str(row["label"])].append(row)

    train_rows: list[dict[str, Any]] = []
    extra_val_rows: list[dict[str, Any]] = []
    custom_test_rows: list[dict[str, Any]] = []
    clinc_intents: list[str] = []
    custom_intents: list[str] = []

    rng = random.Random(seed)
    for label in sorted(by_label):
        items = sorted(by_label[label], key=lambda r: str(r["sample_id"]))
        if val_counts.get(label, 0) >= min_validation_per_intent:
            clinc_intents.append(label)
            train_rows.extend(items)
            continue

        required = min_train_per_intent + min_validation_per_intent + min_custom_test_per_intent
        if len(items) < required:
            raise ContractError(
                f"Custom intent '{label}' outside CLINC150 needs at least {required} reviewed samples "
                f"(train={min_train_per_intent}, val={min_validation_per_intent}, "
                f"test={min_custom_test_per_intent}); found {len(items)}"
            )
        shuffled = list(items)
        rng.shuffle(shuffled)
        val_slice = shuffled[:min_validation_per_intent]
        test_slice = shuffled[min_validation_per_intent : min_validation_per_intent + min_custom_test_per_intent]
        train_slice = shuffled[min_validation_per_intent + min_custom_test_per_intent :]
        custom_intents.append(label)
        train_rows.extend(train_slice)
        extra_val_rows.extend(val_slice)
        custom_test_rows.extend(test_slice)

    return PartitionedNewIntents(
        train_rows=train_rows,
        validation_rows=[*clinc_validation_pool, *extra_val_rows],
        custom_test_rows=custom_test_rows,
        clinc_intents=tuple(clinc_intents),
        custom_intents=tuple(custom_intents),
    )


def build_live_snapshot_from_db(
    *,
    repository: SQLiteRepository,
    output_dir: str | Path,
    champion_version: str,
    champion_schema: dict[str, Any],
    parent_model: dict[str, Any],
    replay_pool_path: str | Path,
    validation_pool_path: str | Path,
    training_policy: dict[str, Any],
    config: SnapshotConfig,
    selected_new_intents: list[str] | None = None,
    min_custom_test_per_intent: int = 5,
) -> dict[str, Any]:
    """Extract confirmed NEW_INTENT rows from Luma SQLite and build an immutable SHA-256 snapshot."""
    db_rows = repository.list_reviewed_records(
        model_version=champion_version,
        review_result=ReviewResult.NEW_INTENT.value,
    )
    selected_set = set(selected_new_intents) if selected_new_intents is not None else None
    reviewed_rows: list[dict[str, Any]] = []
    for row in db_rows:
        label = str(row.get("resolved_label") or row.get("human_label") or "").strip()
        if not label or (selected_set is not None and label not in selected_set):
            continue
        reviewed_rows.append(
            {
                "sample_id": str(row["event_id"]),
                "event_id": str(row["event_id"]),
                "text": str(row["text"]),
                "label": label,
                "domain": str(row.get("predicted_domain") or "discovered"),
            }
        )

    old_training_rows = _read_jsonl(replay_pool_path)
    clinc_validation_pool = _read_jsonl(validation_pool_path)
    partitioned = partition_new_intent_rows(
        reviewed_rows,
        clinc_validation_pool=clinc_validation_pool,
        min_train_per_intent=config.min_train_samples_per_new_intent,
        min_validation_per_intent=config.min_validation_samples_per_new_intent,
        min_custom_test_per_intent=min_custom_test_per_intent,
        seed=config.seed,
    )

    manifest = build_continual_training_snapshot(
        output_dir=output_dir,
        champion_schema=champion_schema,
        parent_model=parent_model,
        confirmed_new_rows=partitioned.train_rows,
        old_training_rows=old_training_rows,
        validation_pool=partitioned.validation_rows,
        training_policy=training_policy,
        config=config,
        repository=repository,
    )
    if partitioned.custom_test_rows:
        _write_jsonl(Path(output_dir) / "custom_test.jsonl", partitioned.custom_test_rows)
    return {
        "manifest": manifest,
        "clinc_intents": list(partitioned.clinc_intents),
        "custom_intents": list(partitioned.custom_intents),
        "custom_test_count": len(partitioned.custom_test_rows),
    }

