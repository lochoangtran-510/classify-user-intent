from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any


class DataProtocolError(ValueError):
    """Raised when a CLINC150 source or generated artifact violates the protocol."""


SENSITIVE_STREAM_FIELDS = {
    "label",
    "true_intent",
    "intent_group",
    "domain",
    "source_sample_id",
}
EXPECTED_SOURCE_COUNTS = {
    "train": 15_000,
    "val": 3_000,
    "test": 4_500,
    "oos_train": 100,
    "oos_val": 100,
    "oos_test": 1_000,
}


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataProtocolError(f"Invalid JSON in {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise DataProtocolError(f"Expected an object in {path}:{line_number}")
            rows.append(value)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataProtocolError(message)


def _intent_maps(
    scenario: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    intent_to_domain: dict[str, str] = {}
    intent_to_group: dict[str, str] = {}
    groups: dict[str, list[str]] = {
        "initial": [],
        "emerging": [],
        "future_unseen": [],
    }
    for domain, assignment in scenario["intent_groups_by_domain"].items():
        for group, labels in assignment.items():
            _require(group in groups, f"Unknown intent group: {group}")
            for label in labels:
                _require(label not in intent_to_group, f"Intent assigned twice: {label}")
                intent_to_domain[label] = domain
                intent_to_group[label] = group
                groups[group].append(label)
    for labels in groups.values():
        labels.sort()
    return intent_to_domain, intent_to_group, groups


def _validate_source(
    source: dict[str, list[list[str]]],
    domains: dict[str, list[str]],
    scenario: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    _require(set(source) == set(EXPECTED_SOURCE_COUNTS), "Unexpected CLINC150 source splits")
    for split, expected in EXPECTED_SOURCE_COUNTS.items():
        _require(len(source[split]) == expected, f"{split} must contain {expected} rows")

    official_labels = {label for labels in domains.values() for label in labels}
    _require(len(domains) == 10, "CLINC150 must contain exactly 10 domains")
    _require(all(len(labels) == 15 for labels in domains.values()), "Each domain needs 15 intents")
    _require(len(official_labels) == 150, "Domain registry must contain 150 unique intents")

    train_counts = Counter(label for _, label in source["train"])
    _require(set(train_counts) == official_labels, "Train labels do not match domains.json")
    _require(set(train_counts.values()) == {100}, "Each train intent must have 100 samples")
    for split, samples_per_intent in (("val", 20), ("test", 30)):
        counts = Counter(label for _, label in source[split])
        _require(set(counts) == official_labels, f"{split} labels do not match domains.json")
        _require(set(counts.values()) == {samples_per_intent}, f"Bad per-intent count in {split}")
    for split in ("oos_train", "oos_val", "oos_test"):
        _require({label for _, label in source[split]} == {"oos"}, f"Bad labels in {split}")

    intent_to_domain, intent_to_group, groups = _intent_maps(scenario)
    _require(set(intent_to_group) == official_labels, "Scenario must assign all 150 intents")
    _require(len(groups["initial"]) == 120, "Scenario needs 120 initial intents")
    _require(len(groups["emerging"]) == 20, "Scenario needs 20 emerging intents")
    _require(len(groups["future_unseen"]) == 10, "Scenario needs 10 future-unseen intents")
    for domain, official_domain_labels in domains.items():
        assignment = scenario["intent_groups_by_domain"].get(domain, {})
        _require(
            set().union(*map(set, assignment.values())) == set(official_domain_labels),
            (f"Scenario/domain mismatch for {domain}"),
        )
        _require(len(assignment["initial"]) == 12, f"{domain} needs 12 initial intents")
        _require(len(assignment["emerging"]) == 2, f"{domain} needs 2 emerging intents")
        _require(len(assignment["future_unseen"]) == 1, f"{domain} needs 1 future intent")

    cohorts = scenario["emerging_cohorts"]
    cohort_labels = [label for labels in cohorts.values() for label in labels]
    _require(len(cohort_labels) == len(set(cohort_labels)), "Emerging cohorts overlap")
    _require(set(cohort_labels) == set(groups["emerging"]), "Cohorts must cover emerging intents")
    return intent_to_domain, intent_to_group, groups


def _source_rows(
    source: dict[str, list[list[str]]],
    intent_to_domain: dict[str, str],
) -> tuple[dict[str, list[dict[str, str]]], list[dict[str, str]]]:
    per_intent: dict[str, list[dict[str, str]]] = defaultdict(list)
    for source_index, (text, label) in enumerate(source["train"]):
        per_intent[label].append(
            {
                "source_sample_id": f"clinc_train_{source_index:05d}",
                "text": text,
                "label": label,
                "domain": intent_to_domain[label],
            }
        )
    oos_rows = [
        {
            "source_sample_id": f"clinc_oos_train_{source_index:03d}",
            "text": text,
            "label": label,
            "domain": "out_of_scope",
        }
        for source_index, (text, label) in enumerate(source["oos_train"])
    ]
    return dict(per_intent), oos_rows


def _take_phase_chunks(
    rows: list[dict[str, str]],
    phases: list[dict[str, Any]],
    count_key: str,
) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    cursor = 0
    for phase in phases:
        count = phase["allocation"].get(count_key, 0)
        result[phase["name"]] = rows[cursor : cursor + count]
        cursor += count
    _require(cursor == len(rows), f"Phase allocations do not consume the {count_key} pool")
    return result


def _pre_phase_rows(
    known_rows: list[dict[str, str]],
    emerging_rows: dict[str, list[dict[str, str]]],
    oos_rows: list[dict[str, str]],
    scenario: dict[str, Any],
    rng: random.Random,
) -> list[tuple[str, dict[str, str]]]:
    phases = scenario["pre_stream"]["phases"]
    rng.shuffle(known_rows)
    rng.shuffle(oos_rows)
    known_by_phase = _take_phase_chunks(known_rows, phases, "initial")
    oos_by_phase = _take_phase_chunks(oos_rows, phases, "oos")

    cohort_for_intent = {
        label: cohort for cohort, labels in scenario["emerging_cohorts"].items() for label in labels
    }
    emerging_by_phase: dict[str, list[dict[str, str]]] = defaultdict(list)
    for label in sorted(emerging_rows):
        label_rows = emerging_rows[label]
        rng.shuffle(label_rows)
        cursor = 0
        cohort = cohort_for_intent[label]
        for phase in phases:
            per_intent = phase["emerging_per_intent"].get(cohort, 0)
            emerging_by_phase[phase["name"]].extend(label_rows[cursor : cursor + per_intent])
            cursor += per_intent
        _require(cursor == len(label_rows), f"Pre phases do not consume emerging intent {label}")

    ordered: list[tuple[str, dict[str, str]]] = []
    for phase in phases:
        name = phase["name"]
        phase_rows = known_by_phase[name] + emerging_by_phase[name] + oos_by_phase[name]
        expected_emerging = sum(
            len(scenario["emerging_cohorts"][cohort]) * per_intent
            for cohort, per_intent in phase["emerging_per_intent"].items()
        )
        expected = phase["allocation"]["initial"] + phase["allocation"]["oos"] + expected_emerging
        _require(len(phase_rows) == expected, f"Bad allocation for pre phase {name}")
        rng.shuffle(phase_rows)
        ordered.extend((name, row) for row in phase_rows)
    return ordered


def _post_phase_rows(
    rows_by_group: dict[str, list[dict[str, str]]],
    scenario: dict[str, Any],
    rng: random.Random,
) -> list[tuple[str, dict[str, str]]]:
    phases = scenario["post_stream"]["phases"]
    chunks_by_group: dict[str, dict[str, list[dict[str, str]]]] = {}
    for group, rows in rows_by_group.items():
        rng.shuffle(rows)
        chunks_by_group[group] = _take_phase_chunks(rows, phases, group)

    ordered: list[tuple[str, dict[str, str]]] = []
    for phase in phases:
        name = phase["name"]
        phase_rows = [
            row
            for group in ("initial", "emerging", "future_unseen", "oos")
            for row in chunks_by_group[group][name]
        ]
        _require(
            len(phase_rows) == sum(phase["allocation"].values()),
            (f"Bad allocation for post phase {name}"),
        )
        rng.shuffle(phase_rows)
        ordered.extend((name, row) for row in phase_rows)
    return ordered


def _stream_and_oracle(
    ordered_rows: list[tuple[str, dict[str, str]]],
    group_by_source_id: dict[str, str],
    stream_name: str,
    start_timestamp: str,
    gap_seconds: tuple[int, int],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    current = datetime.fromisoformat(start_timestamp)
    public_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    prefix = "pre" if stream_name == "pre" else "post"
    for index, (phase, source_row) in enumerate(ordered_rows, start=1):
        current += timedelta(seconds=rng.randint(*gap_seconds))
        event_id = f"evt_{prefix}_{index:06d}"
        public_rows.append(
            {
                "event_id": event_id,
                "timestamp": current.isoformat(),
                "text": source_row["text"],
                "phase": phase,
            }
        )
        oracle_rows.append(
            {
                "event_id": event_id,
                "true_intent": source_row["label"],
                "intent_group": group_by_source_id[source_row["source_sample_id"]],
                "domain": source_row["domain"],
                "source_sample_id": source_row["source_sample_id"],
            }
        )
    return public_rows, oracle_rows


def _phase_counts(
    public_rows: list[dict[str, Any]],
    oracle_rows: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for public, oracle in zip(public_rows, oracle_rows, strict=True):
        result[public["phase"]][oracle["intent_group"]] += 1
    return {phase: dict(sorted(counts.items())) for phase, counts in result.items()}


def build_clinc_openworld_dataset(
    source_path: Path,
    domains_path: Path,
    scenario_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build deterministic initial, pre-stream, post-stream and oracle artifacts."""
    source_path = source_path.resolve()
    domains_path = domains_path.resolve()
    scenario_path = scenario_path.resolve()
    output_dir = output_dir.resolve()

    source = _load_json(source_path)
    domains = _load_json(domains_path)
    scenario = _load_json(scenario_path)
    expected_hashes = scenario["source_sha256"]
    _require(
        _sha256(source_path) == expected_hashes["data_full.json"], "data_full.json hash mismatch"
    )
    _require(_sha256(domains_path) == expected_hashes["domains.json"], "domains.json hash mismatch")
    intent_to_domain, intent_to_group, groups = _validate_source(source, domains, scenario)

    rng = random.Random(scenario["seed"])
    per_intent, oos_rows = _source_rows(source, intent_to_domain)
    initial_rows: list[dict[str, str]] = []
    pre_known: list[dict[str, str]] = []
    pre_emerging: dict[str, list[dict[str, str]]] = {}
    post_by_group: dict[str, list[dict[str, str]]] = {
        "initial": [],
        "emerging": [],
        "future_unseen": [],
        "oos": [],
    }
    group_by_source_id: dict[str, str] = {}

    for label in sorted(per_intent):
        rows = per_intent[label]
        rng.shuffle(rows)
        group = intent_to_group[label]
        for row in rows:
            group_by_source_id[row["source_sample_id"]] = group
        if group == "initial":
            initial_rows.extend(rows[:80])
            pre_known.extend(rows[80:90])
            post_by_group["initial"].extend(rows[90:100])
        elif group == "emerging":
            pre_emerging[label] = rows[:70]
            post_by_group["emerging"].extend(rows[70:100])
        else:
            post_by_group["future_unseen"].extend(rows)

    rng.shuffle(oos_rows)
    for row in oos_rows:
        group_by_source_id[row["source_sample_id"]] = "oos"
    initial_rows.extend(oos_rows[:80])
    pre_oos = oos_rows[80:90]
    post_by_group["oos"].extend(oos_rows[90:100])
    rng.shuffle(initial_rows)

    pre_ordered = _pre_phase_rows(pre_known, pre_emerging, pre_oos, scenario, rng)
    post_ordered = _post_phase_rows(post_by_group, scenario, rng)
    gap = tuple(scenario["timestamp_gap_seconds"])
    pre_public, pre_oracle = _stream_and_oracle(
        pre_ordered,
        group_by_source_id,
        "pre",
        scenario["pre_stream"]["start_timestamp"],
        gap,
        rng,
    )
    post_public, post_oracle = _stream_and_oracle(
        post_ordered,
        group_by_source_id,
        "post",
        scenario["post_stream"]["start_timestamp"],
        gap,
        rng,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "initial_train": output_dir / "initial_train_v1.jsonl",
        "stream_pre": output_dir / "stream_pre.jsonl",
        "oracle_pre": output_dir / "oracle_pre.jsonl",
        "stream_post": output_dir / "stream_post.jsonl",
        "oracle_post": output_dir / "oracle_post.jsonl",
        "label_registry": output_dir / "label_registry_v1.json",
    }
    _write_jsonl(files["initial_train"], initial_rows)
    _write_jsonl(files["stream_pre"], pre_public)
    _write_jsonl(files["oracle_pre"], pre_oracle)
    _write_jsonl(files["stream_post"], post_public)
    _write_jsonl(files["oracle_post"], post_oracle)
    _write_json(
        files["label_registry"],
        {
            "schema_version": "clinc150-openworld-v1",
            "oos_label": "oos",
            "model_v1_known_intents": groups["initial"],
            "model_v2_known_intents": sorted(groups["initial"] + groups["emerging"]),
            "future_unseen_intents": groups["future_unseen"],
            "intent_to_domain": dict(sorted(intent_to_domain.items())),
            "intent_to_group": dict(sorted(intent_to_group.items())),
            "emerging_cohorts": scenario["emerging_cohorts"],
        },
    )

    manifest = {
        "scenario": scenario["scenario"],
        "protocol_version": scenario["protocol_version"],
        "seed": scenario["seed"],
        "source_sha256": {
            "data_full.json": _sha256(source_path),
            "domains.json": _sha256(domains_path),
        },
        "intent_counts": {
            "initial": len(groups["initial"]),
            "emerging": len(groups["emerging"]),
            "future_unseen": len(groups["future_unseen"]),
        },
        "sample_counts": {
            "initial_train": len(initial_rows),
            "stream_pre": len(pre_public),
            "stream_post": len(post_public),
            "official_validation_untouched": len(source["val"]) + len(source["oos_val"]),
            "official_test_untouched": len(source["test"]) + len(source["oos_test"]),
        },
        "phase_counts": {
            "pre": _phase_counts(pre_public, pre_oracle),
            "post": _phase_counts(post_public, post_oracle),
        },
        "artifact_sha256": {name: _sha256(path) for name, path in files.items()},
    }
    _write_json(output_dir / "manifest.json", manifest)
    validate_clinc_openworld_dataset(source_path, domains_path, scenario_path, output_dir)
    return manifest


def _validate_stream_pair(
    public_path: Path,
    oracle_path: Path,
    expected_prefix: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    public_rows = _load_jsonl(public_path)
    oracle_rows = _load_jsonl(oracle_path)
    _require(
        len(public_rows) == len(oracle_rows), f"Stream/oracle size mismatch for {expected_prefix}"
    )
    public_ids = [row.get("event_id") for row in public_rows]
    oracle_ids = [row.get("event_id") for row in oracle_rows]
    _require(public_ids == oracle_ids, f"Stream/oracle event order mismatch for {expected_prefix}")
    _require(len(public_ids) == len(set(public_ids)), f"Duplicate event_id in {expected_prefix}")
    _require(
        all(str(event_id).startswith(expected_prefix) for event_id in public_ids),
        (f"Bad event_id prefix in {expected_prefix}"),
    )
    _require(
        all(not (set(row) & SENSITIVE_STREAM_FIELDS) for row in public_rows),
        (f"Ground-truth leakage in {public_path.name}"),
    )
    timestamps = [datetime.fromisoformat(row["timestamp"]) for row in public_rows]
    _require(
        all(left < right for left, right in pairwise(timestamps)),
        (f"Timestamps are not strictly increasing in {public_path.name}"),
    )
    return public_rows, oracle_rows


def validate_clinc_openworld_dataset(
    source_path: Path,
    domains_path: Path,
    scenario_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Validate label isolation, lineage, chronology, counts and source integrity."""
    source_path = source_path.resolve()
    domains_path = domains_path.resolve()
    scenario_path = scenario_path.resolve()
    output_dir = output_dir.resolve()
    source = _load_json(source_path)
    domains = _load_json(domains_path)
    scenario = _load_json(scenario_path)
    intent_to_domain, intent_to_group, groups = _validate_source(source, domains, scenario)

    _require(
        _sha256(source_path) == scenario["source_sha256"]["data_full.json"],
        ("Official data_full.json was changed"),
    )
    _require(
        _sha256(domains_path) == scenario["source_sha256"]["domains.json"],
        ("Official domains.json was changed"),
    )

    initial_rows = _load_jsonl(output_dir / "initial_train_v1.jsonl")
    pre_public, pre_oracle = _validate_stream_pair(
        output_dir / "stream_pre.jsonl",
        output_dir / "oracle_pre.jsonl",
        "evt_pre_",
    )
    post_public, post_oracle = _validate_stream_pair(
        output_dir / "stream_post.jsonl",
        output_dir / "oracle_post.jsonl",
        "evt_post_",
    )
    _require(
        {row["event_id"] for row in pre_public}.isdisjoint(row["event_id"] for row in post_public),
        "Event IDs overlap between streams",
    )

    per_intent, oos_rows = _source_rows(source, intent_to_domain)
    source_lookup = {
        row["source_sample_id"]: row for rows in [*per_intent.values(), oos_rows] for row in rows
    }
    for public, oracle in zip(
        pre_public + post_public,
        pre_oracle + post_oracle,
        strict=True,
    ):
        source_row = source_lookup.get(oracle["source_sample_id"])
        _require(source_row is not None, f"Unknown source lineage for {oracle['event_id']}")
        _require(
            public["text"] == source_row["text"], f"Text/lineage mismatch: {oracle['event_id']}"
        )
        _require(
            oracle["true_intent"] == source_row["label"],
            (f"Oracle label/lineage mismatch: {oracle['event_id']}"),
        )
        _require(
            oracle["domain"] == source_row["domain"],
            (f"Oracle domain/lineage mismatch: {oracle['event_id']}"),
        )
        expected_group = (
            "oos" if source_row["label"] == "oos" else intent_to_group[source_row["label"]]
        )
        _require(
            oracle["intent_group"] == expected_group,
            (f"Oracle group/lineage mismatch: {oracle['event_id']}"),
        )

    initial_labels = {row["label"] for row in initial_rows if row["label"] != "oos"}
    _require(
        initial_labels == set(groups["initial"]), "Initial train does not have 120 expected labels"
    )
    _require(
        initial_labels.isdisjoint(groups["emerging"]), "Emerging label leaked into initial train"
    )
    _require(
        initial_labels.isdisjoint(groups["future_unseen"]),
        ("Future-unseen label leaked into initial train"),
    )
    initial_counts = Counter(row["label"] for row in initial_rows)
    _require(initial_counts["oos"] == 80, "Initial train must contain 80 OOS samples")
    _require(
        {initial_counts[label] for label in groups["initial"]} == {80},
        ("Every initial intent must have 80 training samples"),
    )

    pre_counts = Counter(row["true_intent"] for row in pre_oracle)
    post_counts = Counter(row["true_intent"] for row in post_oracle)
    _require(
        {pre_counts[label] for label in groups["initial"]} == {10},
        ("Every initial intent must have 10 pre-stream samples"),
    )
    _require(
        {pre_counts[label] for label in groups["emerging"]} == {70},
        ("Every emerging intent must have 70 pre-stream samples"),
    )
    _require(
        not (set(pre_counts) & set(groups["future_unseen"])),
        ("Future-unseen label leaked into pre-stream"),
    )
    _require(pre_counts["oos"] == 10, "Pre-stream must contain 10 OOS samples")
    _require(
        {post_counts[label] for label in groups["initial"]} == {10},
        ("Every initial intent must have 10 post-stream samples"),
    )
    _require(
        {post_counts[label] for label in groups["emerging"]} == {30},
        ("Every emerging intent must have 30 post-stream samples"),
    )
    _require(
        {post_counts[label] for label in groups["future_unseen"]} == {100},
        ("Every future intent must have 100 post-stream samples"),
    )
    _require(post_counts["oos"] == 10, "Post-stream must contain 10 OOS samples")

    source_sets = {
        "initial": {row["source_sample_id"] for row in initial_rows},
        "pre": {row["source_sample_id"] for row in pre_oracle},
        "post": {row["source_sample_id"] for row in post_oracle},
    }
    _require(len(source_sets["initial"]) == len(initial_rows), "Duplicate source in initial train")
    _require(len(source_sets["pre"]) == len(pre_oracle), "Duplicate source in pre-stream")
    _require(len(source_sets["post"]) == len(post_oracle), "Duplicate source in post-stream")
    _require(
        source_sets["initial"].isdisjoint(source_sets["pre"]),
        ("Source sample overlaps initial/pre"),
    )
    _require(
        source_sets["initial"].isdisjoint(source_sets["post"]),
        ("Source sample overlaps initial/post"),
    )
    _require(
        source_sets["pre"].isdisjoint(source_sets["post"]), ("Source sample overlaps pre/post")
    )
    text_sets = {
        "initial": {row["text"] for row in initial_rows},
        "pre": {row["text"] for row in pre_public},
        "post": {row["text"] for row in post_public},
    }
    _require(len(text_sets["initial"]) == len(initial_rows), "Duplicate text in initial train")
    _require(len(text_sets["pre"]) == len(pre_public), "Duplicate text in pre-stream")
    _require(len(text_sets["post"]) == len(post_public), "Duplicate text in post-stream")
    _require(text_sets["initial"].isdisjoint(text_sets["pre"]), "Text overlaps initial/pre")
    _require(text_sets["initial"].isdisjoint(text_sets["post"]), "Text overlaps initial/post")
    _require(text_sets["pre"].isdisjoint(text_sets["post"]), "Text overlaps pre/post")

    expected_pre_phases = [phase["name"] for phase in scenario["pre_stream"]["phases"]]
    expected_post_phases = [phase["name"] for phase in scenario["post_stream"]["phases"]]
    for rows, expected_phases, name in (
        (pre_public, expected_pre_phases, "pre"),
        (post_public, expected_post_phases, "post"),
    ):
        observed = list(dict.fromkeys(row["phase"] for row in rows))
        _require(observed == expected_phases, f"Incorrect phase order in {name}-stream")

    manifest = _load_json(output_dir / "manifest.json")
    expected_counts = {
        "initial_train": 9_680,
        "stream_pre": 2_610,
        "stream_post": 2_810,
        "official_validation_untouched": 3_100,
        "official_test_untouched": 5_500,
    }
    _require(manifest["sample_counts"] == expected_counts, "Manifest sample counts are incorrect")
    for name, expected_hash in manifest["artifact_sha256"].items():
        filename = {
            "initial_train": "initial_train_v1.jsonl",
            "stream_pre": "stream_pre.jsonl",
            "oracle_pre": "oracle_pre.jsonl",
            "stream_post": "stream_post.jsonl",
            "oracle_post": "oracle_post.jsonl",
            "label_registry": "label_registry_v1.json",
        }[name]
        _require(_sha256(output_dir / filename) == expected_hash, f"Artifact hash mismatch: {name}")

    return {
        "status": "DATA PROTOCOL READY",
        "scenario": scenario["scenario"],
        "sample_counts": expected_counts,
        "pre_phase_counts": _phase_counts(pre_public, pre_oracle),
        "post_phase_counts": _phase_counts(post_public, post_oracle),
    }
