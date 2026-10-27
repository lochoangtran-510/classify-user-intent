from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from intent_mlops.retraining.evidence import canonical_sha256
from intent_mlops.training.contracts import ContractError, TrainingInputContract


@dataclass(frozen=True)
class SnapshotConfig:
    candidate_version: str
    data_version: str
    schema_version: str
    min_train_samples_per_new_intent: int
    min_total_new_train_samples: int
    replay_per_old_intent: int | None
    replay_oos_samples: int = 25
    min_validation_samples_per_new_intent: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("candidate_version", "data_version", "schema_version"):
            if not str(getattr(self, name)).strip():
                raise ContractError(f"{name} must not be empty")
        for name in (
            "min_train_samples_per_new_intent",
            "min_total_new_train_samples",
            "min_validation_samples_per_new_intent",
        ):
            if int(getattr(self, name)) < 1:
                raise ContractError(f"{name} must be positive")
        if self.replay_per_old_intent is not None and self.replay_per_old_intent < 0:
            raise ContractError("replay_per_old_intent must be non-negative or null")
        if self.replay_oos_samples < 0:
            raise ContractError("replay_oos_samples must be non-negative")


def build_continual_training_snapshot(
    *,
    output_dir: str | Path,
    champion_schema: dict[str, Any],
    parent_model: dict[str, Any],
    confirmed_new_rows: Iterable[dict[str, Any]],
    old_training_rows: Iterable[dict[str, Any]],
    validation_pool: Iterable[dict[str, Any]],
    training_policy: dict[str, Any],
    config: SnapshotConfig,
    repository=None,
) -> dict[str, Any]:
    """Build a leak-free new+replay snapshot using confirmed labels only."""
    frozen_training_policy = False
    training_policy_sha256: str
    if "policy" in training_policy:
        declared_policy_sha256 = training_policy.get("policy_sha256")
        wrapped = training_policy["policy"]
        if (
            not isinstance(wrapped, dict)
            or wrapped.get("status") != "frozen"
            or wrapped.get("scope") != "continual_qlora"
        ):
            raise ContractError("training policy envelope is invalid")
        if declared_policy_sha256 != canonical_sha256(wrapped):
            raise ContractError("frozen training policy hash is invalid")
        training_policy = wrapped
        frozen_training_policy = True
        training_policy_sha256 = str(declared_policy_sha256)
    else:
        training_policy_sha256 = canonical_sha256(training_policy)
    if training_policy.get("initialization") != "champion_adapter":
        raise ContractError("continual training must initialize from the champion adapter")
    if frozen_training_policy:
        frozen_replay = training_policy.get("data", {}).get("replay_per_old_intent")
        frozen_n_min = training_policy.get("min_train_samples_per_new_intent")
        if frozen_replay != config.replay_per_old_intent:
            raise ContractError("snapshot replay differs from the frozen training policy")
        if int(frozen_n_min) != config.min_train_samples_per_new_intent:
            raise ContractError("snapshot n_min differs from the frozen training policy")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    old_intents = _schema_labels(champion_schema)
    oos_label = str(champion_schema.get("oos_label", "oos"))
    new_rows = _normalize_rows(confirmed_new_rows, source="confirmed_new_rows")
    old_rows = _normalize_rows(old_training_rows, source="old_training_rows")
    validation = _normalize_rows(validation_pool, source="validation_pool")

    leaked_known = sorted({row["label"] for row in new_rows} & old_intents)
    if leaked_known:
        raise ContractError(
            "confirmed-new rows contain champion labels: " + ", ".join(leaked_known)
        )
    counts = Counter(row["label"] for row in new_rows)
    ready_intents = sorted(
        label
        for label, count in counts.items()
        if count >= config.min_train_samples_per_new_intent and label != oos_label
    )
    ready_samples = sum(counts[label] for label in ready_intents)
    if not ready_intents or ready_samples < config.min_total_new_train_samples:
        raise ContractError("confirmed data does not satisfy task-free data-readiness thresholds")
    train_rows = [row for row in new_rows if row["label"] in set(ready_intents)]
    replay_rows = _sample_replay(
        old_rows,
        old_intents=old_intents,
        oos_label=oos_label,
        per_intent=config.replay_per_old_intent,
        oos_samples=(0 if config.replay_per_old_intent == 0 else config.replay_oos_samples),
        seed=config.seed,
    )
    unlocked_labels = old_intents | set(ready_intents)
    validation_rows = [row for row in validation if row["label"] in unlocked_labels]
    new_validation_counts = Counter(
        row["label"] for row in validation_rows if row["label"] in ready_intents
    )
    missing_validation = [
        label
        for label in ready_intents
        if new_validation_counts[label] < config.min_validation_samples_per_new_intent
    ]
    if missing_validation:
        raise ContractError(
            "new-intent validation pools are insufficient: " + ", ".join(missing_validation)
        )
    old_validation_labels = {row["label"] for row in validation_rows if row["label"] in old_intents}
    if old_validation_labels != old_intents:
        missing = sorted(old_intents - old_validation_labels)
        raise ContractError("old-intent validation coverage is missing: " + ", ".join(missing))

    training_ids = {row["sample_id"] for row in [*train_rows, *replay_rows]}
    validation_ids = {row["sample_id"] for row in validation_rows}
    overlap = training_ids & validation_ids
    if overlap:
        raise ContractError("training and validation samples overlap")

    candidate_schema = _candidate_schema(
        champion_schema, ready_intents=ready_intents, schema_version=config.schema_version
    )
    resolved_parent = {
        **parent_model,
        "supported_intents": sorted(old_intents),
        "candidate_version": config.candidate_version,
        "data_version": config.data_version,
        "replay_version": _replay_version(config.replay_per_old_intent),
        "training_policy_sha256": training_policy_sha256,
    }
    resolved_training = {
        **training_policy,
        "data": {
            **dict(training_policy.get("data", {})),
            "replay_per_old_intent": config.replay_per_old_intent,
            "replay_oos_samples": config.replay_oos_samples,
            "include_unconfirmed_intents": False,
            "unlocked_new_intents": ready_intents,
        },
        "checkpoint_selection": {
            "metric": "harmonic_old_new_macro_f1",
            "old_macro_f1_floor": training_policy.get("checkpoint_selection", {}).get(
                "old_macro_f1_floor", 0.0
            ),
            "new_macro_f1_floor": training_policy.get("checkpoint_selection", {}).get(
                "new_macro_f1_floor", 0.0
            ),
            "early_stopping_patience": training_policy.get("checkpoint_selection", {}).get(
                "early_stopping_patience", 3
            ),
        },
    }

    _write_jsonl(output / "train.jsonl", train_rows)
    _write_jsonl(output / "replay.jsonl", replay_rows)
    _write_jsonl(output / "validation.jsonl", validation_rows)
    _write_json(output / "label_schema.json", candidate_schema)
    _write_json(output / "parent_model.json", resolved_parent)
    (output / "training_config.yaml").write_text(
        yaml.safe_dump(resolved_training, sort_keys=False), encoding="utf-8"
    )
    artifacts = (
        "train.jsonl",
        "validation.jsonl",
        "replay.jsonl",
        "label_schema.json",
        "parent_model.json",
        "training_config.yaml",
    )
    manifest = {
        "manifest_version": "2.0",
        "champion_version": str(parent_model.get("model_version", "unknown")),
        "candidate_version": config.candidate_version,
        "comparison_id": (
            f"{parent_model.get('model_version', 'unknown')}--{config.candidate_version}"
        ),
        "expected_schema_version": config.schema_version,
        "observed_schema_version": candidate_schema["schema_version"],
        "schema_valid": True,
        "duplicate_count": 0,
        "leakage_count": 0,
        "unconfirmed_intent_samples": 0,
        "old_intents": sorted(old_intents),
        "new_intents": ready_intents,
        "new_intent_train_counts": {
            label: sum(row["label"] == label for row in train_rows) for label in ready_intents
        },
        "new_intent_validation_counts": dict(sorted(new_validation_counts.items())),
        "training_validation_overlap_count": 0,
        "replay_per_old_intent": config.replay_per_old_intent,
        "replay_sample_count": len(replay_rows),
        "min_train_samples_per_new_intent": config.min_train_samples_per_new_intent,
        "min_total_new_train_samples": config.min_total_new_train_samples,
        "training_policy_sha256": training_policy_sha256,
        "validation_unlock_rule": "champion_labels_plus_confirmed_ready_intents",
        "artifact_sha256": {name: _sha256(output / name) for name in artifacts},
    }
    _write_json(output / "promotion_data_manifest.json", manifest)
    TrainingInputContract().validate(output)
    if repository is not None:
        from intent_mlops.retraining.lineage import register_snapshot
        register_snapshot(repository, output)
    return manifest


def _schema_labels(schema: dict[str, Any]) -> set[str]:
    values = schema.get("intents")
    if not isinstance(values, list) or not values:
        raise ContractError("champion schema must contain intents")
    labels = {str(item["name"]) if isinstance(item, dict) else str(item) for item in values}
    if len(labels) != len(values):
        raise ContractError("champion schema contains duplicate intents")
    return labels


def _normalize_rows(rows: Iterable[dict[str, Any]], *, source: str) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        sample_id = next(
            (
                str(row[name])
                for name in ("sample_id", "source_sample_id", "event_id", "id")
                if row.get(name) is not None and str(row[name]).strip()
            ),
            None,
        )
        text = str(row.get("text", "")).strip()
        label = str(row.get("label", row.get("true_label", ""))).strip()
        if sample_id is None or not text or not label:
            raise ContractError(f"{source} row {index} requires sample_id, text and label")
        if sample_id in seen:
            raise ContractError(f"{source} contains duplicate sample_id {sample_id}")
        seen.add(sample_id)
        normalized.append(
            {
                **row,
                "sample_id": sample_id,
                "text": text,
                "label": label,
            }
        )
    return normalized


def _sample_replay(
    rows: list[dict[str, Any]],
    *,
    old_intents: set[str],
    oos_label: str,
    per_intent: int | None,
    oos_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["label"] in old_intents or row["label"] == oos_label:
            groups[row["label"]].append(row)
    missing = sorted(label for label in old_intents if not groups[label])
    if missing:
        raise ContractError("replay source is missing old intents: " + ", ".join(missing))
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for label in sorted(old_intents):
        values = list(groups[label])
        rng.shuffle(values)
        count = len(values) if per_intent is None else min(per_intent, len(values))
        selected.extend(values[:count])
    oos_values = list(groups.get(oos_label, []))
    rng.shuffle(oos_values)
    selected.extend(oos_values[:oos_samples])
    rng.shuffle(selected)
    return selected


def _candidate_schema(
    champion_schema: dict[str, Any], *, ready_intents: list[str], schema_version: str
) -> dict[str, Any]:
    existing = list(champion_schema["intents"])
    max_id = max(
        (int(item.get("id", -1)) for item in existing if isinstance(item, dict)),
        default=-1,
    )
    additions = [
        {"id": max_id + index + 1, "name": label, "domain": "discovered"}
        for index, label in enumerate(ready_intents)
    ]
    return {
        **{key: value for key, value in champion_schema.items() if key != "stage"},
        "schema_version": schema_version,
        "intents": [*existing, *additions],
    }


def _replay_version(per_intent: int | None) -> str:
    return "full-old" if per_intent is None else f"r{per_intent}-per-old-intent"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
