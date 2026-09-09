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

from intent_mlops.data.clinc_openworld import DataProtocolError

STAGES = ("stage0", "stage1", "stage2", "stage3")
STREAM_STAGES = STAGES[1:]
SENSITIVE_STREAM_FIELDS = {
    "stage",
    "stage_id",
    "phase",
    "benchmark_stage",
    "benchmark_phase",
    "label",
    "true_intent",
    "intent_status",
    "origin_stage",
    "domain",
    "source_sample_id",
    "label_release_sequence",
}
EXPECTED_SOURCE_COUNTS = {
    "train": 15_000,
    "val": 3_000,
    "test": 4_500,
    "oos_train": 100,
    "oos_val": 100,
    "oos_test": 1_000,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataProtocolError(message)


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
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataProtocolError(f"Invalid JSON in {path}:{line_number}") from exc
            _require(isinstance(row, dict), f"Expected an object in {path}:{line_number}")
            rows.append(row)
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


def _scenario_maps(
    scenario: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    label_to_domain: dict[str, str] = {}
    label_to_stage: dict[str, str] = {}
    groups = {stage: [] for stage in STAGES}
    for domain, assignment in scenario["intent_groups_by_domain"].items():
        _require(set(assignment) == set(STAGES), f"Bad stage assignment for {domain}")
        for stage, labels in assignment.items():
            for label in labels:
                _require(label not in label_to_stage, f"Intent assigned twice: {label}")
                label_to_domain[label] = domain
                label_to_stage[label] = stage
                groups[stage].append(label)
    for labels in groups.values():
        labels.sort()
    return label_to_domain, label_to_stage, groups


def _validate_source_and_scenario(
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
    for split in ("oos_train", "oos_val", "oos_test"):
        _require({label for _, label in source[split]} == {"oos"}, f"Bad labels in {split}")

    label_to_domain, label_to_stage, groups = _scenario_maps(scenario)
    _require(set(label_to_stage) == official_labels, "Scenario must assign all 150 intents")
    expected_group_sizes = {"stage0": 90, "stage1": 20, "stage2": 20, "stage3": 20}
    _require(
        {stage: len(labels) for stage, labels in groups.items()} == expected_group_sizes,
        ("Scenario must use the 90/20/20/20 intent split"),
    )
    for domain, labels in domains.items():
        assignment = scenario["intent_groups_by_domain"][domain]
        _require(
            set().union(*(set(values) for values in assignment.values())) == set(labels),
            (f"Scenario/domain mismatch for {domain}"),
        )
        per_domain = {stage: len(assignment[stage]) for stage in STAGES}
        _require(
            per_domain == {"stage0": 9, "stage1": 2, "stage2": 2, "stage3": 2},
            (f"Domain {domain} must use 9/2/2/2"),
        )

    for stage in STREAM_STAGES:
        early = scenario["early_emergence_intents"][stage]
        _require(len(early) == 5 and len(set(early)) == 5, f"{stage} needs five early intents")
        _require(set(early) < set(groups[stage]), f"Bad early-emergence labels for {stage}")
        _require(
            len({label_to_domain[label] for label in early}) == 5,
            (f"Early intents in {stage} must span five domains"),
        )
    return label_to_domain, label_to_stage, groups


def _source_rows(
    source: dict[str, list[list[str]]],
    label_to_domain: dict[str, str],
) -> tuple[dict[str, list[dict[str, str]]], list[dict[str, str]]]:
    per_intent: dict[str, list[dict[str, str]]] = defaultdict(list)
    for index, (text, label) in enumerate(source["train"]):
        per_intent[label].append(
            {
                "source_sample_id": f"clinc_train_{index:05d}",
                "text": text,
                "label": label,
                "domain": label_to_domain[label],
            }
        )
    oos = [
        {
            "source_sample_id": f"clinc_oos_train_{index:03d}",
            "text": text,
            "label": label,
            "domain": "out_of_scope",
        }
        for index, (text, label) in enumerate(source["oos_train"])
    ]
    return dict(per_intent), oos


def _balanced_take(
    rows_by_label: dict[str, list[dict[str, str]]],
    count: int,
    rng: random.Random,
) -> list[dict[str, str]]:
    working = {label: list(rows) for label, rows in rows_by_label.items() if rows}
    for rows in working.values():
        rng.shuffle(rows)
    selected: list[dict[str, str]] = []
    while len(selected) < count:
        active_labels = [label for label, rows in working.items() if rows]
        _require(bool(active_labels), f"Known pool exhausted after {len(selected)} rows")
        rng.shuffle(active_labels)
        for label in active_labels:
            selected.append(working[label].pop())
            if len(selected) == count:
                break
    rng.shuffle(selected)
    return selected


def _phase_counts(
    stream_rows: list[dict[str, Any]],
    oracle_rows: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, int]]]:
    counters: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for _event, oracle in zip(stream_rows, oracle_rows, strict=True):
        status = oracle["intent_status"]
        category = "new" if status.endswith("_new_intent") else status
        counters[oracle["benchmark_stage"]][oracle["benchmark_phase"]][category] += 1
    return {
        stage: {phase: dict(sorted(counts.items())) for phase, counts in phases.items()}
        for stage, phases in counters.items()
    }


def _build_stage_rows(
    stage: str,
    known_pool: dict[str, list[dict[str, str]]],
    new_pool: dict[str, list[dict[str, str]]],
    oos_pool: list[dict[str, str]],
    scenario: dict[str, Any],
    rng: random.Random,
) -> tuple[list[tuple[str, dict[str, str], str]], dict[str, list[dict[str, str]]]]:
    phases = scenario["phase_template"]
    known_total = sum(phase["known"] for phase in phases)
    known = _balanced_take(known_pool, known_total, rng)
    known_cursor = 0

    early_labels = set(scenario["early_emergence_intents"][stage])
    remaining_new: dict[str, list[dict[str, str]]] = {}
    early_new: list[dict[str, str]] = []
    strong_new: list[dict[str, str]] = []
    for label in sorted(new_pool):
        rows = list(new_pool[label])
        rng.shuffle(rows)
        if label in early_labels:
            early_new.extend(rows[:10])
            strong_new.extend(rows[10:20])
            remaining_new[label] = rows[20:]
        else:
            strong_new.extend(rows[:15])
            remaining_new[label] = rows[15:]
    rng.shuffle(early_new)
    rng.shuffle(strong_new)

    oos_needed = sum(phase["oos"] for phase in phases)
    oos_events = [dict(rng.choice(oos_pool)) for _ in range(oos_needed)]
    oos_cursor = 0
    new_by_phase = {"stable": [], "early_emergence": early_new, "strong_emergence": strong_new}
    ordered: list[tuple[str, dict[str, str], str]] = []
    for phase in phases:
        phase_name = phase["name"]
        known_rows = known[known_cursor : known_cursor + phase["known"]]
        known_cursor += phase["known"]
        oos_rows = oos_events[oos_cursor : oos_cursor + phase["oos"]]
        oos_cursor += phase["oos"]
        new_rows = new_by_phase[phase_name]
        _require(
            len(new_rows) == phase["new"], f"Bad new-intent allocation in {stage}/{phase_name}"
        )
        phase_rows = [
            *((row, "known") for row in known_rows),
            *((row, f"{stage}_new_intent") for row in new_rows),
            *((row, "original_oos") for row in oos_rows),
        ]
        _require(len(phase_rows) == phase["events"], f"Bad event count in {stage}/{phase_name}")
        rng.shuffle(phase_rows)
        ordered.extend((phase_name, row, status) for row, status in phase_rows)
    return ordered, remaining_new


def build_clinc_staged_dataset(
    source_path: Path,
    domains_path: Path,
    scenario_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build a deterministic 90→110→130→150 CLINC150 replay protocol."""
    source_path = source_path.resolve()
    domains_path = domains_path.resolve()
    scenario_path = scenario_path.resolve()
    output_dir = output_dir.resolve()
    source = _load_json(source_path)
    domains = _load_json(domains_path)
    scenario = _load_json(scenario_path)
    _require(
        _sha256(source_path) == scenario["source_sha256"]["data_full.json"],
        ("data_full.json hash mismatch"),
    )
    _require(
        _sha256(domains_path) == scenario["source_sha256"]["domains.json"],
        ("domains.json hash mismatch"),
    )
    label_to_domain, label_to_stage, groups = _validate_source_and_scenario(
        source, domains, scenario
    )
    rng = random.Random(scenario["seed"])
    per_intent, oos_rows = _source_rows(source, label_to_domain)
    for rows in per_intent.values():
        rng.shuffle(rows)
    rng.shuffle(oos_rows)

    train_per_intent = scenario["initial_training"]["samples_per_intent"]
    oos_train_count = scenario["initial_training"]["oos_samples"]
    initial_train: list[dict[str, str]] = []
    stage0_holdout: dict[str, list[dict[str, str]]] = {}
    for label in groups["stage0"]:
        initial_train.extend(per_intent[label][:train_per_intent])
        stage0_holdout[label] = per_intent[label][train_per_intent:]
    initial_train.extend(oos_rows[:oos_train_count])
    oos_stream_pool = oos_rows[oos_train_count:]
    rng.shuffle(initial_train)

    known_pool = dict(stage0_holdout)
    current_timestamp = datetime.fromisoformat(scenario["stream_start_timestamp"])
    min_gap, max_gap = scenario["timestamp_gap_seconds"]
    label_delay = scenario["label_delay_events"]
    stream_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    sequence = 0
    for stage in STREAM_STAGES:
        new_pool = {label: per_intent[label] for label in groups[stage]}
        ordered, remaining_new = _build_stage_rows(
            stage, known_pool, new_pool, oos_stream_pool, scenario, rng
        )
        for phase, row, status in ordered:
            sequence += 1
            current_timestamp += timedelta(seconds=rng.randint(min_gap, max_gap))
            event_id = f"evt_{sequence:06d}"
            stream_rows.append(
                {
                    "event_id": event_id,
                    "timestamp": current_timestamp.isoformat(),
                    "text": row["text"],
                }
            )
            origin_stage = "oos" if status == "original_oos" else label_to_stage[row["label"]]
            oracle_rows.append(
                {
                    "event_id": event_id,
                    "benchmark_stage": stage,
                    "benchmark_phase": phase,
                    "arrival_sequence": sequence,
                    "label_release_sequence": sequence + label_delay,
                    "true_intent": row["label"],
                    "intent_status": status,
                    "origin_stage": origin_stage,
                    "domain": row["domain"],
                    "source_sample_id": row["source_sample_id"],
                }
            )
        known_pool = {**known_pool, **remaining_new}

    output_dir.mkdir(parents=True, exist_ok=True)
    validation_pool = [
        {
            "sample_id": f"clinc_val_{index:05d}",
            "text": text,
            "label": label,
            "domain": label_to_domain[label],
        }
        for index, (text, label) in enumerate(source["val"])
    ]
    validation_pool.extend(
        {
            "sample_id": f"clinc_oos_val_{index:03d}",
            "text": text,
            "label": "oos",
            "domain": "out_of_scope",
        }
        for index, (text, _label) in enumerate(source["oos_val"])
    )
    test_pool = [
        {
            "sample_id": f"clinc_test_{index:05d}",
            "text": text,
            "label": label,
            "domain": label_to_domain[label],
        }
        for index, (text, label) in enumerate(source["test"])
    ]
    test_pool.extend(
        {
            "sample_id": f"clinc_oos_test_{index:04d}",
            "text": text,
            "label": "oos",
            "domain": "out_of_scope",
        }
        for index, (text, _label) in enumerate(source["oos_test"])
    )
    files = {
        "initial_train_stage0": output_dir / "initial_train_stage0.jsonl",
        "stream": output_dir / "stream.jsonl",
        "oracle": output_dir / "oracle.jsonl",
        "label_registry": output_dir / "label_registry.json",
        "validation_pool": output_dir / "validation_pool.jsonl",
        "test_pool": output_dir / "test_pool.jsonl",
    }
    _write_jsonl(files["initial_train_stage0"], initial_train)
    _write_jsonl(files["stream"], stream_rows)
    _write_jsonl(files["oracle"], oracle_rows)
    _write_jsonl(files["validation_pool"], validation_pool)
    _write_jsonl(files["test_pool"], test_pool)
    _write_json(
        files["label_registry"],
        {
            "schema_version": "clinc150-cgid-90-20-20-20-v1",
            "oos_label": "oos",
            "intent_to_domain": dict(sorted(label_to_domain.items())),
            "intent_to_origin_stage": dict(sorted(label_to_stage.items())),
            "known_intents_after_stage": {
                stage: sorted(label for current in STAGES[: index + 1] for label in groups[current])
                for index, stage in enumerate(STAGES)
            },
            "early_emergence_intents": scenario["early_emergence_intents"],
        },
    )
    manifest = {
        "scenario": scenario["scenario"],
        "protocol_version": scenario["protocol_version"],
        "seed": scenario["seed"],
        "intent_counts": {stage: len(groups[stage]) for stage in STAGES},
        "known_intents_after_stage": {"stage0": 90, "stage1": 110, "stage2": 130, "stage3": 150},
        "sample_counts": {
            "initial_train_stage0": len(initial_train),
            "stream": len(stream_rows),
            "oracle": len(oracle_rows),
            "events_per_stream_stage": 2_000,
            "official_validation_untouched": len(source["val"]) + len(source["oos_val"]),
            "official_test_untouched": len(source["test"]) + len(source["oos_test"]),
        },
        "held_out_pool_counts": {
            "validation": len(validation_pool),
            "test": len(test_pool),
        },
        "phase_counts": _phase_counts(stream_rows, oracle_rows),
        "label_delay_events": label_delay,
        "source_reuse_policy": {
            "training_vs_stream": "disjoint",
            "non_oos_within_stage": "unique",
            "known_across_stages": "may_repeat_as_recurring_production_traffic",
            "oos_stream": f"sampled_with_replacement_from_{len(oos_stream_pool)}_withheld_rows",
        },
        "source_sha256": {
            "data_full.json": _sha256(source_path),
            "domains.json": _sha256(domains_path),
        },
        "artifact_sha256": {name: _sha256(path) for name, path in files.items()},
    }
    _write_json(output_dir / "manifest.json", manifest)
    validate_clinc_staged_dataset(source_path, domains_path, scenario_path, output_dir)
    return manifest


def validate_clinc_staged_dataset(
    source_path: Path,
    domains_path: Path,
    scenario_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Validate chronology, isolation, stage composition, delayed labels and lineage."""
    source_path = source_path.resolve()
    domains_path = domains_path.resolve()
    scenario_path = scenario_path.resolve()
    output_dir = output_dir.resolve()
    source = _load_json(source_path)
    domains = _load_json(domains_path)
    scenario = _load_json(scenario_path)
    label_to_domain, _label_to_stage, groups = _validate_source_and_scenario(
        source, domains, scenario
    )
    _require(
        _sha256(source_path) == scenario["source_sha256"]["data_full.json"],
        ("Official data_full.json was changed"),
    )
    _require(
        _sha256(domains_path) == scenario["source_sha256"]["domains.json"],
        ("Official domains.json was changed"),
    )

    initial = _load_jsonl(output_dir / "initial_train_stage0.jsonl")
    stream = _load_jsonl(output_dir / "stream.jsonl")
    oracle = _load_jsonl(output_dir / "oracle.jsonl")
    validation_pool = _load_jsonl(output_dir / "validation_pool.jsonl")
    test_pool = _load_jsonl(output_dir / "test_pool.jsonl")
    _require(len(stream) == len(oracle) == 6_000, "Stream and oracle must contain 6,000 rows")
    _require(
        [row["event_id"] for row in stream] == [row["event_id"] for row in oracle],
        ("Stream/oracle alignment failed"),
    )
    _require(
        [row["event_id"] for row in stream] == [f"evt_{index:06d}" for index in range(1, 6001)],
        ("Event IDs must be unique and sequential"),
    )
    _require(
        all(not (set(row) & SENSITIVE_STREAM_FIELDS) for row in stream),
        ("Ground-truth leakage in public stream"),
    )
    timestamps = [datetime.fromisoformat(row["timestamp"]) for row in stream]
    _require(
        all(left < right for left, right in pairwise(timestamps)),
        ("Stream timestamps are not strictly increasing"),
    )

    initial_counts = Counter(row["label"] for row in initial)
    _require(
        {label for label in initial_counts if label != "oos"} == set(groups["stage0"]),
        ("Initial train must expose exactly 90 intents"),
    )
    _require(
        {initial_counts[label] for label in groups["stage0"]} == {80},
        ("Every stage0 intent needs 80 initial samples"),
    )
    _require(initial_counts["oos"] == 25, "Initial train needs 25 OOS samples")
    validation_counts = Counter(row["label"] for row in validation_pool)
    test_counts = Counter(row["label"] for row in test_pool)
    all_labels = set().union(*(set(labels) for labels in groups.values()))
    _require(
        {validation_counts[label] for label in all_labels} == {20}
        and validation_counts["oos"] == 100,
        "Validation pool must preserve the untouched official split",
    )
    _require(
        {test_counts[label] for label in all_labels} == {30} and test_counts["oos"] == 1_000,
        "Test pool must preserve the frozen official split",
    )
    initial_source_ids = {row["source_sample_id"] for row in initial}
    _require(len(initial_source_ids) == len(initial), "Duplicate source in initial train")

    per_intent, oos_rows = _source_rows(source, label_to_domain)
    source_lookup = {
        row["source_sample_id"]: row for rows in [*per_intent.values(), oos_rows] for row in rows
    }
    stream_source_ids = {row["source_sample_id"] for row in oracle}
    _require(initial_source_ids.isdisjoint(stream_source_ids), "Training source leaked into stream")
    label_delay = scenario["label_delay_events"]
    for event, truth in zip(stream, oracle, strict=True):
        source_row = source_lookup[truth["source_sample_id"]]
        _require(event["text"] == source_row["text"], f"Text/lineage mismatch: {event['event_id']}")
        _require(
            truth["true_intent"] == source_row["label"],
            (f"Label/lineage mismatch: {event['event_id']}"),
        )
        _require(
            truth["domain"] == source_row["domain"],
            (f"Domain/lineage mismatch: {event['event_id']}"),
        )
        _require(
            truth["label_release_sequence"] == truth["arrival_sequence"] + label_delay,
            (f"Bad delayed label sequence: {event['event_id']}"),
        )

    phase_template = scenario["phase_template"]
    for stage_index, stage in enumerate(STREAM_STAGES, start=1):
        stage_pairs = [
            (event, truth)
            for event, truth in zip(stream, oracle, strict=True)
            if truth["benchmark_stage"] == stage
        ]
        _require(len(stage_pairs) == 2_000, f"{stage} must contain 2,000 events")
        observed_phases = list(dict.fromkeys(truth["benchmark_phase"] for _, truth in stage_pairs))
        _require(
            observed_phases == [phase["name"] for phase in phase_template],
            (f"Bad phase order in {stage}"),
        )
        known_labels = {label for old_stage in STAGES[:stage_index] for label in groups[old_stage]}
        new_labels = set(groups[stage])
        non_oos_ids: list[str] = []
        per_new_label = Counter()
        for event, truth in stage_pairs:
            if truth["intent_status"] == "known":
                _require(
                    truth["true_intent"] in known_labels, f"Unknown label marked known in {stage}"
                )
                non_oos_ids.append(truth["source_sample_id"])
            elif truth["intent_status"] == f"{stage}_new_intent":
                _require(truth["true_intent"] in new_labels, f"Wrong new label in {stage}")
                _require(
                    truth["benchmark_phase"] != "stable",
                    f"New intent leaked into stable phase of {stage}",
                )
                non_oos_ids.append(truth["source_sample_id"])
                per_new_label[truth["true_intent"]] += 1
            else:
                _require(truth["intent_status"] == "original_oos", f"Bad status in {stage}")
        _require(
            len(non_oos_ids) == len(set(non_oos_ids)), (f"Non-OOS source duplicated within {stage}")
        )
        early_labels = set(scenario["early_emergence_intents"][stage])
        _require(
            {per_new_label[label] for label in early_labels} == {20},
            (f"Early labels need 20 events in {stage}"),
        )
        _require(
            {per_new_label[label] for label in new_labels - early_labels} == {15},
            (f"Strong-only labels need 15 events in {stage}"),
        )

    expected_phase_counts = {
        stage: {
            "stable": {"known": 475, "original_oos": 25},
            "early_emergence": {"known": 425, "new": 50, "original_oos": 25},
            "strong_emergence": {"known": 675, "new": 275, "original_oos": 50},
        }
        for stage in STREAM_STAGES
    }
    actual_phase_counts = _phase_counts(stream, oracle)
    _require(
        actual_phase_counts == expected_phase_counts, "Stage/phase traffic ratios are incorrect"
    )

    manifest = _load_json(output_dir / "manifest.json")
    _require(
        manifest["sample_counts"]
        == {
            "initial_train_stage0": 7_225,
            "stream": 6_000,
            "oracle": 6_000,
            "events_per_stream_stage": 2_000,
            "official_validation_untouched": 3_100,
            "official_test_untouched": 5_500,
        },
        "Manifest sample counts are incorrect",
    )
    artifact_paths = {
        "initial_train_stage0": output_dir / "initial_train_stage0.jsonl",
        "stream": output_dir / "stream.jsonl",
        "oracle": output_dir / "oracle.jsonl",
        "label_registry": output_dir / "label_registry.json",
        "validation_pool": output_dir / "validation_pool.jsonl",
        "test_pool": output_dir / "test_pool.jsonl",
    }
    for name, path in artifact_paths.items():
        _require(_sha256(path) == manifest["artifact_sha256"][name], f"Hash mismatch: {name}")
    return {
        "status": "STAGED DATA PROTOCOL READY",
        "scenario": scenario["scenario"],
        "intent_counts": manifest["intent_counts"],
        "known_intents_after_stage": manifest["known_intents_after_stage"],
        "sample_counts": manifest["sample_counts"],
        "phase_counts": actual_phase_counts,
        "label_delay_events": label_delay,
    }
