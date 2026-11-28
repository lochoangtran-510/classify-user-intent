"""Post-hoc sensitivity of promotion decisions to the OOD F1 drop margin.

Reads the stored decision files of the seven retraining rounds of the main
stream and re-evaluates only the ``G4_ood:paired_f1_delta_lcb`` condition for
several margins. Every other recorded gate check is kept as stored. The stream
is NOT re-run: later champions, data and cycles are unchanged by this analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

OOD_CHECK = "paired_f1_delta_lcb"
MARGINS = [0.020, 0.025, 0.030, 0.035, 0.040]

# Round order of the main stream (90 -> 107 -> 117 intents).
ROUNDS = [
    ("promotion/cluster20-development/decision.json", "cluster20"),
    ("promotion/stage2-backlog-development/decision.json", "stage2-backlog"),
    (
        (
            "modal/full-stream-20260928/remote/decisions/"
            "a988da6069904454877c4826388da1c8/promotion/decision.json"
        ),
        "s3046",
    ),
    (
        (
            "modal/full-stream-20260928/remote/decisions/"
            "dca3fa77e00c4ba18c2c864a14752739/promotion/decision.json"
        ),
        "s3548",
    ),
    (
        (
            "modal/full-stream-20260928/remote/decisions/"
            "1605faf4e12643018148228ef45a6047/promotion/decision.json"
        ),
        "s4295",
    ),
    (
        (
            "modal/full-stream-20260928/remote/decisions/"
            "d4d8dcfb3d904489a630eb9386be7219/promotion/decision.json"
        ),
        "s4798",
    ),
    (
        (
            "modal/full-stream-20260928/remote/decisions/"
            "a754001f775d4a55b7e54a6f09a217dd/promotion/decision.json"
        ),
        "s5541",
    ),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _other_checks_pass(gates: dict) -> tuple[bool, list[str]]:
    failed = []
    for gate, body in gates.items():
        for name, passed in body["checks"].items():
            if gate == "G4_ood" and name == OOD_CHECK:
                continue
            if not passed:
                failed.append(f"{gate}:{name}")
    return not failed, failed


def build_report(runtime: Path) -> dict:
    rounds = []
    for rel, label in ROUNDS:
        path = runtime / rel
        decision = json.loads(path.read_text())
        ood = decision["estimates"]["ood"]
        lcb = ood["delta_f1"]["lower"]
        others_ok, failed_others = _other_checks_pass(decision["gates"])
        rounds.append(
            {
                "round": label,
                "comparison_id": decision["comparison_id"],
                "source": rel,
                "source_sha256": _sha256(path),
                "recorded_accepted": decision["accepted"],
                "ood_f1_delta_point": ood["delta_f1"]["point"],
                "ood_f1_delta_lcb": lcb,
                "other_checks_pass": others_ok,
                "other_failed_checks": failed_others,
                "min_margin_for_ood_check": max(0.0, -lcb),
            }
        )

    table = []
    for margin in MARGINS:
        ood_only = sum(r["ood_f1_delta_lcb"] >= -margin for r in rounds)
        full = sum(
            r["ood_f1_delta_lcb"] >= -margin and r["other_checks_pass"] for r in rounds
        )
        table.append(
            {
                "ood_f1_drop_margin": margin,
                "passes_ood_check_only": ood_only,
                "passes_all_gates": full,
                "total": len(rounds),
            }
        )
    return {
        "analysis": "posthoc_ood_margin_sensitivity",
        "note": (
            "Recomputed from stored decisions; the stream was not re-run. "
            "Only the OOD F1 lower-bound check varies; other recorded checks "
            "are held at their stored values."
        ),
        "rounds": rounds,
        "table": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("runtime"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runtime/promotion-sensitivity/ood-margin-sensitivity.json"),
    )
    args = parser.parse_args()
    report = build_report(args.runtime)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for row in report["table"]:
        print(
            f"margin={row['ood_f1_drop_margin']:.3f}  "
            f"ood-only={row['passes_ood_check_only']}/{row['total']}  "
            f"all-gates={row['passes_all_gates']}/{row['total']}"
        )
    for r in report["rounds"]:
        print(
            f"{r['round']:15s} accepted={r['recorded_accepted']!s:5s} "
            f"lcb={r['ood_f1_delta_lcb']:+.4f} other_fail={r['other_failed_checks']}"
        )


if __name__ == "__main__":
    main()
