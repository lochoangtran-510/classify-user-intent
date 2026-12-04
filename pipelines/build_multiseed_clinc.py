"""Generate and validate multi-seed CLINC150 90/20/20/20 staged stream datasets.

Keeps seed 42 (clinc_cgid_90_20_20_20_v1) untouched and generates additional
domain-stratified intent-order seeds using the exact same protocol invariants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from intent_mlops.data import build_clinc_staged_dataset, validate_clinc_staged_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "data/raw/clinc150/data_full.json"
DEFAULT_DOMAINS = PROJECT_ROOT / "data/raw/clinc150/domains.json"
SEED42_SCENARIO = PROJECT_ROOT / "data/scenarios/clinc_cgid_90_20_20_20_v1.json"
SEED42_OUTPUT = PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_scenario_for_seed(
    *,
    seed: int,
    domains_path: Path,
    source_path: Path,
    template_scenario: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically build a 9/2/2/2 domain-stratified scenario for a seed."""
    domains: dict[str, list[str]] = json.loads(domains_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    sorted_domains = sorted(domains)

    intent_groups_by_domain: dict[str, dict[str, list[str]]] = {}
    for domain in sorted_domains:
        labels = sorted(domains[domain])
        rng.shuffle(labels)
        intent_groups_by_domain[domain] = {
            "stage0": sorted(labels[:9]),
            "stage1": sorted(labels[9:11]),
            "stage2": sorted(labels[11:13]),
            "stage3": sorted(labels[13:15]),
        }

    early_emergence_intents: dict[str, list[str]] = {}
    for stage in ("stage1", "stage2", "stage3"):
        chosen_domains = sorted(rng.sample(sorted_domains, 5))
        early_emergence_intents[stage] = [
            rng.choice(intent_groups_by_domain[domain][stage])
            for domain in chosen_domains
        ]

    return {
        "scenario": f"clinc_cgid_90_20_20_20_seed{seed}",
        "protocol_version": template_scenario["protocol_version"],
        "seed": seed,
        "source_sha256": {
            "data_full.json": _sha256(source_path),
            "domains.json": _sha256(domains_path),
        },
        "stream_start_timestamp": template_scenario["stream_start_timestamp"],
        "timestamp_gap_seconds": template_scenario["timestamp_gap_seconds"],
        "label_delay_events": template_scenario["label_delay_events"],
        "initial_training": template_scenario["initial_training"],
        "phase_template": template_scenario["phase_template"],
        "intent_groups_by_domain": intent_groups_by_domain,
        "early_emergence_intents": early_emergence_intents,
    }


def build_seeds(seeds: list[int], *, overwrite: bool = False) -> list[dict[str, Any]]:
    template = json.loads(SEED42_SCENARIO.read_text(encoding="utf-8"))
    reports: list[dict[str, Any]] = []
    for seed in seeds:
        if seed == 42:
            report = validate_clinc_staged_dataset(
                DEFAULT_SOURCE, DEFAULT_DOMAINS, SEED42_SCENARIO, SEED42_OUTPUT
            )
            reports.append({"seed": 42, "output_dir": str(SEED42_OUTPUT), **report})
            continue
        scenario_path = PROJECT_ROOT / f"data/scenarios/clinc_cgid_90_20_20_20_seed{seed}.json"
        output_dir = PROJECT_ROOT / f"data/processed/clinc_cgid_90_20_20_20_seed{seed}"
        if scenario_path.exists() and not overwrite:
            scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
            if scenario.get("seed") != seed:
                raise ValueError(f"Existing scenario {scenario_path} has wrong seed")
        else:
            scenario = generate_scenario_for_seed(
                seed=seed,
                domains_path=DEFAULT_DOMAINS,
                source_path=DEFAULT_SOURCE,
                template_scenario=template,
            )
            scenario_path.parent.mkdir(parents=True, exist_ok=True)
            scenario_path.write_text(
                json.dumps(scenario, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if not (output_dir / "manifest.json").is_file() or overwrite:
            build_clinc_staged_dataset(DEFAULT_SOURCE, DEFAULT_DOMAINS, scenario_path, output_dir)
        report = validate_clinc_staged_dataset(
            DEFAULT_SOURCE, DEFAULT_DOMAINS, scenario_path, output_dir
        )
        reports.append({"seed": seed, "output_dir": str(output_dir), **report})
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    reports = build_seeds(args.seeds, overwrite=args.overwrite)
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
