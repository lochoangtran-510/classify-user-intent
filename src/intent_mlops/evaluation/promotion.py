from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any


class PromotionProtocolError(ValueError):
    """Raised when evidence or a frozen policy violates the staged protocol."""


@dataclass(frozen=True)
class MetricEstimate:
    point: float
    lower: float
    upper: float


@dataclass(frozen=True)
class PromotionEvidence:
    root: Path
    manifest: dict[str, Any]
    old_rows: tuple[dict[str, Any], ...]
    new_rows: tuple[dict[str, Any], ...]
    ood_rows: tuple[dict[str, Any], ...]

    @property
    def comparison_id(self) -> str:
        return str(
            self.manifest.get(
                "comparison_id",
                f"{self.manifest.get('champion_version', 'champion')}--"
                f"{self.manifest.get('candidate_version', 'candidate')}",
            )
        )

    @property
    def artifact_sha256(self) -> dict[str, str]:
        names = (
            "manifest.json",
            "old_predictions.jsonl",
            "new_predictions.jsonl",
            "ood_predictions.jsonl",
        )
        return {name: _file_sha256(self.root / name) for name in names}

    @classmethod
    def load(cls, root: str | Path) -> PromotionEvidence:
        directory = Path(root)
        if not directory.is_dir():
            raise PromotionProtocolError(f"promotion evidence directory is missing: {directory}")
        manifest = _load_json(directory / "manifest.json")
        old_rows = tuple(_load_jsonl(directory / "old_predictions.jsonl"))
        new_rows = tuple(_load_jsonl(directory / "new_predictions.jsonl"))
        ood_rows = tuple(_load_jsonl(directory / "ood_predictions.jsonl"))
        evidence = cls(directory, manifest, old_rows, new_rows, ood_rows)
        evidence.validate()
        return evidence

    def validate(self) -> None:
        required_manifest = {
            "evidence_version",
            "comparison_id",
            "evaluation_mode",
            "champion_version",
            "candidate_version",
            "expected_schema_version",
            "observed_schema_version",
            "schema_valid",
            "duplicate_count",
            "leakage_count",
            "new_intent_train_counts",
            "new_intent_evaluation_counts",
            "train_evaluation_overlap_count",
            "old_intents",
            "new_intents",
            "calibration",
            "serving",
        }
        missing = sorted(required_manifest - set(self.manifest))
        if missing:
            raise PromotionProtocolError(
                f"promotion evidence manifest is missing: {', '.join(missing)}"
            )
        calibration = self.manifest["calibration"]
        serving = self.manifest["serving"]
        if not isinstance(calibration, dict) or not isinstance(serving, dict):
            raise PromotionProtocolError("calibration and serving must be JSON objects")
        required_serving = {
            "invalid_output_rate",
            "peak_vram_gb",
            "candidate_p95_latency_ms",
            "champion_p95_latency_ms",
            "model_load_success",
            "api_smoke_test_passed",
        }
        missing_serving = sorted(required_serving - set(serving))
        if missing_serving:
            raise PromotionProtocolError(
                "serving evidence is missing: " + ", ".join(missing_serving)
            )
        if int(calibration.get("future_intent_samples", -1)) != 0:
            raise PromotionProtocolError("future intents leaked into OOD calibration")
        if calibration.get("threshold_locked_before_evaluation") is not True:
            raise PromotionProtocolError("candidate OOD threshold was not locked before evaluation")
        required_old = {"sample_id", "true_label", "champion_label", "candidate_label"}
        required_new = {"sample_id", "true_label", "candidate_label"}
        required_ood = {
            "sample_id",
            "is_ood",
            "champion_score",
            "candidate_score",
            "champion_is_ood",
            "candidate_is_ood",
        }
        _validate_rows("old", self.old_rows, required_old)
        _validate_rows("new", self.new_rows, required_new)
        _validate_rows("ood", self.ood_rows, required_ood)
        for row in self.ood_rows:
            for field in ("is_ood", "champion_is_ood", "candidate_is_ood"):
                if not isinstance(row[field], bool):
                    raise PromotionProtocolError(f"OOD field {field} must be boolean")
            for field in ("champion_score", "candidate_score"):
                try:
                    value = float(row[field])
                except (TypeError, ValueError) as exc:
                    raise PromotionProtocolError(f"OOD field {field} must be numeric") from exc
                if not math.isfinite(value):
                    raise PromotionProtocolError(f"OOD field {field} must be finite")
        for field in ("model_load_success", "api_smoke_test_passed"):
            if not isinstance(serving[field], bool):
                raise PromotionProtocolError(f"serving field {field} must be boolean")
        numeric_serving = {
            field: float(serving[field])
            for field in (
                "invalid_output_rate",
                "peak_vram_gb",
                "candidate_p95_latency_ms",
                "champion_p95_latency_ms",
            )
        }
        if not 0.0 <= numeric_serving["invalid_output_rate"] <= 1.0:
            raise PromotionProtocolError("invalid_output_rate must be between 0 and 1")
        if any(
            not math.isfinite(value) or value <= 0.0
            for field, value in numeric_serving.items()
            if field != "invalid_output_rate"
        ):
            raise PromotionProtocolError("VRAM and latency values must be positive and finite")
        identifiers = [
            str(row["sample_id"])
            for rows in (self.old_rows, self.new_rows, self.ood_rows)
            for row in rows
        ]
        if len(identifiers) != len(set(identifiers)):
            raise PromotionProtocolError("prediction slices contain overlapping sample IDs")
        old_labels = {str(row["true_label"]) for row in self.old_rows}
        new_labels = {str(row["true_label"]) for row in self.new_rows}
        if old_labels & new_labels:
            raise PromotionProtocolError("old and new intent label sets overlap")
        declared_old = {str(value) for value in self.manifest["old_intents"]}
        declared_new = {str(value) for value in self.manifest["new_intents"]}
        if old_labels != declared_old or new_labels != declared_new:
            raise PromotionProtocolError(
                "prediction label sets differ from the declared champion/candidate partition"
            )
        declared_counts = self.manifest["new_intent_train_counts"]
        if not isinstance(declared_counts, dict):
            raise PromotionProtocolError("new_intent_train_counts must be a JSON object")
        if set(declared_counts) != new_labels:
            raise PromotionProtocolError(
                "new-intent training counts differ from the new evaluation label set"
            )
        evaluation_counts = self.manifest["new_intent_evaluation_counts"]
        if not isinstance(evaluation_counts, dict) or set(evaluation_counts) != new_labels:
            raise PromotionProtocolError(
                "new-intent evaluation counts differ from the new evaluation label set"
            )
        observed_evaluation_counts = {
            label: sum(str(row["true_label"]) == label for row in self.new_rows)
            for label in new_labels
        }
        if {
            str(key): int(value) for key, value in evaluation_counts.items()
        } != observed_evaluation_counts:
            raise PromotionProtocolError("new-intent evaluation counts are incorrect")
        if int(self.manifest["train_evaluation_overlap_count"]) != 0:
            raise PromotionProtocolError("training and promotion evaluation samples overlap")


@dataclass(frozen=True)
class PromotionDecision:
    accepted: bool
    comparison_id: str
    evaluation_mode: str
    policy_id: str
    policy_hash: str
    gates: dict[str, dict[str, Any]]
    estimates: dict[str, Any]

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(
            f"{gate_name}:{reason}"
            for gate_name, gate in self.gates.items()
            for reason in gate.get("reasons", [])
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "comparison_id": self.comparison_id,
            "evaluation_mode": self.evaluation_mode,
            "policy_id": self.policy_id,
            "policy_hash": self.policy_hash,
            "gates": self.gates,
            "estimates": self.estimates,
            "reasons": list(self.reasons),
        }


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionProtocolError(f"invalid JSON file: {path}") from exc
    if not isinstance(value, dict):
        raise PromotionProtocolError(f"JSON object expected: {path}")
    return value


def _load_jsonl(path: Path, *, allow_empty: bool = False) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionProtocolError(f"invalid JSONL file: {path}") from exc
    if (not rows and not allow_empty) or not all(isinstance(row, dict) for row in rows):
        raise PromotionProtocolError(f"non-empty JSON objects expected: {path}")
    return rows


def _validate_rows(name: str, rows: tuple[dict[str, Any], ...], required: set[str]) -> None:
    if not rows:
        raise PromotionProtocolError(f"{name} prediction slice is empty")
    for index, row in enumerate(rows):
        missing = sorted(required - set(row))
        if missing:
            raise PromotionProtocolError(f"{name} row {index} is missing: {', '.join(missing)}")
    identifiers = [str(row["sample_id"]) for row in rows]
    if len(identifiers) != len(set(identifiers)):
        raise PromotionProtocolError(f"{name} prediction slice contains duplicate IDs")


def _canonical_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        raise PromotionProtocolError("cannot compute a confidence interval without samples")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _estimate(point: float, bootstrap_values: list[float], confidence: float) -> MetricEstimate:
    alpha = (1.0 - confidence) / 2.0
    return MetricEstimate(
        point=point,
        lower=_quantile(bootstrap_values, alpha),
        upper=_quantile(bootstrap_values, 1.0 - alpha),
    )


def _macro_f1(rows: list[dict[str, Any]], prediction_field: str) -> float:
    labels = sorted({str(row["true_label"]) for row in rows})
    scores: list[float] = []
    for label in labels:
        tp = sum(
            str(row["true_label"]) == label and str(row[prediction_field]) == label for row in rows
        )
        fp = sum(
            str(row["true_label"]) != label and str(row[prediction_field]) == label for row in rows
        )
        fn = sum(
            str(row["true_label"]) == label and str(row[prediction_field]) != label for row in rows
        )
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return sum(scores) / len(scores)


def _ood_f1(rows: list[dict[str, Any]], prediction_field: str) -> float:
    tp = sum(bool(row["is_ood"]) and bool(row[prediction_field]) for row in rows)
    fp = sum(not bool(row["is_ood"]) and bool(row[prediction_field]) for row in rows)
    fn = sum(bool(row["is_ood"]) and not bool(row[prediction_field]) for row in rows)
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def _auprc(rows: tuple[dict[str, Any], ...], score_field: str) -> float:
    positives = sum(bool(row["is_ood"]) for row in rows)
    if not positives:
        raise PromotionProtocolError("OOD evidence contains no positive samples")
    grouped: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(float(row[score_field]), []).append(row)
    true_positives = false_positives = 0
    previous_recall = 0.0
    area = 0.0
    for score in sorted(grouped, reverse=True):
        for row in grouped[score]:
            if bool(row["is_ood"]):
                true_positives += 1
            else:
                false_positives += 1
        recall = true_positives / positives
        precision = true_positives / (true_positives + false_positives)
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return area


def _auroc(rows: tuple[dict[str, Any], ...], score_field: str) -> float:
    positives = sum(bool(row["is_ood"]) for row in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        raise PromotionProtocolError("AUROC requires positive and negative OOD samples")
    grouped: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(float(row[score_field]), []).append(row)
    true_positives = false_positives = 0
    previous_fpr = previous_tpr = area = 0.0
    for score in sorted(grouped, reverse=True):
        for row in grouped[score]:
            if bool(row["is_ood"]):
                true_positives += 1
            else:
                false_positives += 1
        fpr = false_positives / negatives
        tpr = true_positives / positives
        area += (fpr - previous_fpr) * (tpr + previous_tpr) / 2.0
        previous_fpr, previous_tpr = fpr, tpr
    return area


def _fpr95(rows: tuple[dict[str, Any], ...], score_field: str) -> float:
    positives = sum(bool(row["is_ood"]) for row in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        raise PromotionProtocolError("FPR95 requires positive and negative OOD samples")
    grouped: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(float(row[score_field]), []).append(row)
    tp = fp = 0
    for score in sorted(grouped, reverse=True):
        for row in grouped[score]:
            if bool(row["is_ood"]):
                tp += 1
            else:
                fp += 1
        if tp / positives >= 0.95:
            return fp / negatives
    return 1.0


def _stratified_indices(rows: tuple[dict[str, Any], ...], field: str) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(str(row[field]), []).append(index)
    return [groups[label] for label in sorted(groups)]


def _bootstrap_rows(
    rows: tuple[dict[str, Any], ...], groups: list[list[int]], rng: random.Random
) -> list[dict[str, Any]]:
    return [rows[rng.choice(group)] for group in groups for _ in group]


def _wilson_upper(successes: int, total: int, confidence: float) -> float:
    if total <= 0:
        raise PromotionProtocolError("known-FPR evidence contains no negative samples")
    z = NormalDist().inv_cdf(confidence)
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = proportion + z * z / (2.0 * total)
    spread = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
    return min(1.0, (centre + spread) / denominator)


def analyze_evidence(
    evidence: PromotionEvidence,
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    if resamples < 100:
        raise PromotionProtocolError("paired bootstrap requires at least 100 resamples")
    if not 0.5 < confidence < 1.0:
        raise PromotionProtocolError("confidence must be between 0.5 and 1.0")
    rng = random.Random(seed)

    old_rows = evidence.old_rows
    old_groups = _stratified_indices(old_rows, "true_label")
    old_champion = _macro_f1(list(old_rows), "champion_label")
    old_candidate = _macro_f1(list(old_rows), "candidate_label")
    old_deltas: list[float] = []
    for _ in range(resamples):
        sample = _bootstrap_rows(old_rows, old_groups, rng)
        old_deltas.append(
            _macro_f1(sample, "candidate_label") - _macro_f1(sample, "champion_label")
        )

    new_rows = evidence.new_rows
    new_groups = _stratified_indices(new_rows, "true_label")
    new_candidate = _macro_f1(list(new_rows), "candidate_label")
    new_values = [
        _macro_f1(_bootstrap_rows(new_rows, new_groups, rng), "candidate_label")
        for _ in range(resamples)
    ]
    combined_candidate = _macro_f1(
        [*old_rows, *new_rows],
        "candidate_label",
    )

    ood_rows = evidence.ood_rows
    ood_groups = _stratified_indices(ood_rows, "is_ood")
    champion_ood_f1 = _ood_f1(list(ood_rows), "champion_is_ood")
    candidate_ood_f1 = _ood_f1(list(ood_rows), "candidate_is_ood")
    ood_deltas: list[float] = []
    for _ in range(resamples):
        sample = _bootstrap_rows(ood_rows, ood_groups, rng)
        ood_deltas.append(_ood_f1(sample, "candidate_is_ood") - _ood_f1(sample, "champion_is_ood"))

    negative_rows = [row for row in ood_rows if not bool(row["is_ood"])]
    candidate_false_positives = sum(bool(row["candidate_is_ood"]) for row in negative_rows)
    known_fpr = candidate_false_positives / len(negative_rows)

    return {
        "evidence_artifact_sha256": evidence.artifact_sha256,
        "bootstrap": {
            "method": "paired_class_stratified_percentile",
            "resamples": resamples,
            "confidence": confidence,
            "seed": seed,
        },
        "old": {
            "champion_macro_f1": old_champion,
            "candidate_macro_f1": old_candidate,
            "delta_macro_f1": asdict(
                _estimate(old_candidate - old_champion, old_deltas, confidence)
            ),
            "sample_count": len(old_rows),
            "intent_count": len(old_groups),
        },
        "new": {
            "candidate_macro_f1": asdict(_estimate(new_candidate, new_values, confidence)),
            "sample_count": len(new_rows),
            "intent_count": len(new_groups),
        },
        "combined": {
            "candidate_macro_f1": combined_candidate,
            "sample_count": len(old_rows) + len(new_rows),
            "intent_count": len(old_groups) + len(new_groups),
        },
        "ood": {
            "champion_f1": champion_ood_f1,
            "candidate_f1": candidate_ood_f1,
            "delta_f1": asdict(
                _estimate(candidate_ood_f1 - champion_ood_f1, ood_deltas, confidence)
            ),
            "champion_auprc": _auprc(ood_rows, "champion_score"),
            "candidate_auprc": _auprc(ood_rows, "candidate_score"),
            "champion_auroc": _auroc(ood_rows, "champion_score"),
            "candidate_auroc": _auroc(ood_rows, "candidate_score"),
            "champion_fpr95": _fpr95(ood_rows, "champion_score"),
            "candidate_fpr95": _fpr95(ood_rows, "candidate_score"),
            "candidate_known_fpr": known_fpr,
            "candidate_known_fpr_upper": _wilson_upper(
                candidate_false_positives, len(negative_rows), confidence
            ),
            "sample_count": len(ood_rows),
        },
        "serving": dict(evidence.manifest["serving"]),
    }


def build_sensitivity_report(draft: dict[str, Any], evidence: PromotionEvidence) -> dict[str, Any]:
    if evidence.manifest.get("evaluation_mode") != "development":
        raise PromotionProtocolError("sensitivity analysis requires evidence marked as development")
    development_checks = _data_gate_checks(evidence, draft["data_gate"])
    failed_data_checks = [name for name, passed in development_checks.items() if not passed]
    if failed_data_checks:
        raise PromotionProtocolError(
            "Stage-1 evidence failed data checks: " + ", ".join(failed_data_checks)
        )
    bootstrap = draft["bootstrap"]
    estimates = analyze_evidence(
        evidence,
        resamples=int(bootstrap["resamples"]),
        confidence=float(bootstrap["confidence"]),
        seed=int(bootstrap["seed"]),
    )
    grids = draft["sensitivity"]
    old_lcb = estimates["old"]["delta_macro_f1"]["lower"]
    new_lcb = estimates["new"]["candidate_macro_f1"]["lower"]
    ood_lcb = estimates["ood"]["delta_f1"]["lower"]
    fpr95_delta = estimates["ood"]["candidate_fpr95"] - estimates["ood"]["champion_fpr95"]
    known_fpr_upper = estimates["ood"]["candidate_known_fpr_upper"]
    serving = estimates["serving"]
    latency_ratio = float(serving["candidate_p95_latency_ms"]) / float(
        serving["champion_p95_latency_ms"]
    )

    def rows(values: list[Any], predicate) -> list[dict[str, Any]]:
        return [{"value": value, "passes": bool(predicate(float(value)))} for value in values]

    report = {
        "report_version": "2.0",
        "policy_id": draft["policy_id"],
        "development_comparison_id": evidence.comparison_id,
        "candidate_version": evidence.manifest["candidate_version"],
        "evidence_manifest_sha256": _canonical_hash(evidence.manifest),
        "estimates": estimates,
        "sensitivity": {
            "old_f1_margin": rows(grids["old_f1_margin"], lambda value: old_lcb >= -value),
            "new_f1_floor": rows(grids["new_f1_floor"], lambda value: new_lcb >= value),
            "ood_f1_drop_margin": rows(
                grids["ood_f1_drop_margin"], lambda value: ood_lcb >= -value
            ),
            "fpr95_increase_margin": rows(
                grids["fpr95_increase_margin"], lambda value: fpr95_delta <= value
            ),
            "known_fpr_budget": rows(
                grids["known_fpr_budget"], lambda value: known_fpr_upper <= value
            ),
            "p95_latency_ratio": rows(
                grids["p95_latency_ratio"], lambda value: latency_ratio <= value
            ),
        },
        "observed": {
            "old_delta_lcb": old_lcb,
            "new_macro_f1_lcb": new_lcb,
            "ood_f1_delta_lcb": ood_lcb,
            "fpr95_delta": fpr95_delta,
            "known_fpr_upper": known_fpr_upper,
            "p95_latency_ratio": latency_ratio,
        },
    }
    report["report_sha256"] = _canonical_hash(report)
    return report


def freeze_policy(
    draft: dict[str, Any],
    sensitivity_report: dict[str, Any],
    selection: dict[str, Any],
    *,
    frozen_at: str,
) -> dict[str, Any]:
    if sensitivity_report.get("policy_id") != draft.get("policy_id"):
        raise PromotionProtocolError("sensitivity report belongs to a different policy")
    expected_report_hash = sensitivity_report.get("report_sha256")
    unhashed_report = {
        key: value for key, value in sensitivity_report.items() if key != "report_sha256"
    }
    if expected_report_hash != _canonical_hash(unhashed_report):
        raise PromotionProtocolError("sensitivity report hash is invalid")
    selected = selection.get("selected", {})
    required = {
        "old_f1_margin",
        "new_f1_floor",
        "ood_f1_drop_margin",
        "fpr95_increase_margin",
        "known_fpr_budget",
        "p95_latency_ratio",
    }
    missing = sorted(required - set(selected))
    if missing or any(selected.get(name) is None for name in required):
        raise PromotionProtocolError(
            "policy selection is incomplete: " + ", ".join(missing or sorted(required))
        )
    for name in required:
        allowed = [float(value) for value in draft["sensitivity"][name]]
        if float(selected[name]) not in allowed:
            raise PromotionProtocolError(f"selected {name} was not analyzed in sensitivity grid")
    policy = {
        "policy_schema_version": "2.0",
        "policy_id": draft["policy_id"],
        "status": "frozen",
        "scope": "generic_label_set_comparison",
        "frozen_at": frozen_at,
        "source_sensitivity_sha256": expected_report_hash,
        "bootstrap": dict(draft["bootstrap"]),
        "data_gate": dict(draft["data_gate"]),
        "selected": {name: float(selected[name]) for name in sorted(required)},
        "operations": dict(draft["operations"]),
    }
    return {"policy": policy, "policy_sha256": _canonical_hash(policy)}


def load_frozen_policy(path: str | Path) -> dict[str, Any]:
    envelope = _load_json(Path(path))
    policy = envelope.get("policy")
    if (
        not isinstance(policy, dict)
        or policy.get("status") != "frozen"
        or policy.get("scope") != "generic_label_set_comparison"
    ):
        raise PromotionProtocolError("a frozen promotion policy is required")
    if envelope.get("policy_sha256") != _canonical_hash(policy):
        raise PromotionProtocolError("frozen promotion policy hash is invalid")
    return envelope


def evaluate_development_policy(
    draft: dict[str, Any], selected: dict[str, Any], evidence: PromotionEvidence,
) -> PromotionDecision:
    """Run exploratory gates without producing a falsely frozen policy artifact."""
    if set(selected) != set(draft["sensitivity"]):
        raise PromotionProtocolError("development promotion selection is incomplete")
    if any(value not in draft["sensitivity"][key] for key, value in selected.items()):
        raise PromotionProtocolError("development promotion selection is outside the grid")
    policy = {
        "policy_id": draft["policy_id"], "status": "development",
        "scope": "generic_label_set_comparison", "selected": selected,
        "bootstrap": draft["bootstrap"], "data_gate": draft["data_gate"],
        "operations": draft["operations"],
    }
    return evaluate_frozen_policy(
        {"policy": policy, "policy_sha256": _canonical_hash(policy)}, evidence,
        allow_development_evidence=True, _allow_unfrozen_development=True,
    )


def evaluate_frozen_policy(
    envelope: dict[str, Any],
    evidence: PromotionEvidence,
    *,
    allow_development_evidence: bool = False,
    allow_development_stage: bool | None = None,
    _allow_unfrozen_development: bool = False,
) -> PromotionDecision:
    policy = envelope["policy"]
    if (
        not (policy.get("status") == "frozen" or (
            _allow_unfrozen_development and policy.get("status") == "development"
            and evidence.manifest.get("evaluation_mode") == "development"
        ))
        or policy.get("scope") != "generic_label_set_comparison"
        or envelope.get("policy_sha256") != _canonical_hash(policy)
    ):
        raise PromotionProtocolError("a hash-verified generic frozen promotion policy is required")
    if allow_development_stage is not None:
        # Backward-compatible alias for artifacts/scripts created before the
        # controller stopped using stage terminology.
        allow_development_evidence = bool(allow_development_stage)
    evidence_mode = str(evidence.manifest.get("evaluation_mode", ""))
    if evidence_mode not in {"development", "confirmatory"}:
        raise PromotionProtocolError(
            "promotion evidence evaluation_mode must be development or confirmatory"
        )
    if evidence_mode == "development" and not allow_development_evidence:
        raise PromotionProtocolError(
            "development evidence cannot be used as a confirmatory promotion result"
        )
    is_development = evidence_mode == "development"
    bootstrap = policy["bootstrap"]
    estimates = analyze_evidence(
        evidence,
        resamples=int(bootstrap["resamples"]),
        confidence=float(bootstrap["confidence"]),
        seed=int(bootstrap["seed"]),
    )
    selected = policy["selected"]
    data_rules = policy["data_gate"]
    data_checks = _data_gate_checks(evidence, data_rules)
    old_lcb = estimates["old"]["delta_macro_f1"]["lower"]
    new_lcb = estimates["new"]["candidate_macro_f1"]["lower"]
    ood_lcb = estimates["ood"]["delta_f1"]["lower"]
    fpr95_delta = estimates["ood"]["candidate_fpr95"] - estimates["ood"]["champion_fpr95"]
    known_fpr_upper = estimates["ood"]["candidate_known_fpr_upper"]
    serving = estimates["serving"]
    latency_ratio = float(serving["candidate_p95_latency_ms"]) / float(
        serving["champion_p95_latency_ms"]
    )
    operations = policy["operations"]
    gate_checks = {
        "G1_data": data_checks,
        "G2_old": {"paired_delta_lcb": old_lcb >= -float(selected["old_f1_margin"])},
        "G3_new": {"macro_f1_lcb": new_lcb >= float(selected["new_f1_floor"])},
        "G4_ood": {
            "paired_f1_delta_lcb": ood_lcb >= -float(selected["ood_f1_drop_margin"]),
            "fpr95_delta": fpr95_delta <= float(selected["fpr95_increase_margin"]),
            "known_fpr_upper": known_fpr_upper <= float(selected["known_fpr_budget"]),
        },
        "G5_serving": {
            "invalid_output": float(serving["invalid_output_rate"])
            <= float(operations["max_invalid_output_rate"]),
            "peak_vram": float(serving["peak_vram_gb"]) <= float(operations["max_peak_vram_gb"]),
            "p95_latency_ratio": latency_ratio <= float(selected["p95_latency_ratio"]),
            "model_load": not bool(operations.get("require_model_load", True))
            or serving["model_load_success"] is True,
            "api_smoke": not bool(operations.get("require_api_smoke_test", True))
            or serving["api_smoke_test_passed"] is True,
        },
    }
    gates: dict[str, dict[str, Any]] = {}
    for gate_name, checks in gate_checks.items():
        reasons = [name for name, passed in checks.items() if not passed]
        gates[gate_name] = {
            "accepted": not reasons,
            "checks": checks,
            "reasons": reasons,
        }
    accepted = all(gate["accepted"] for gate in gates.values())
    return PromotionDecision(
        accepted=accepted,
        comparison_id=evidence.comparison_id,
        evaluation_mode="policy_development" if is_development else "confirmatory",
        policy_id=str(policy["policy_id"]),
        policy_hash=str(envelope["policy_sha256"]),
        gates=gates,
        estimates=estimates,
    )


def _data_gate_checks(evidence: PromotionEvidence, data_rules: dict[str, Any]) -> dict[str, bool]:
    data = evidence.manifest
    new_counts = {str(key): int(value) for key, value in data["new_intent_train_counts"].items()}
    observed_old = {str(row["true_label"]) for row in evidence.old_rows}
    observed_new = {str(row["true_label"]) for row in evidence.new_rows}
    declared_old = {str(value) for value in data["old_intents"]}
    declared_new = {str(value) for value in data["new_intents"]}
    return {
        "schema_valid": data["schema_valid"] is True,
        "schema_version": data["observed_schema_version"] == data["expected_schema_version"],
        "duplicates": int(data["duplicate_count"]) == 0,
        "leakage": int(data["leakage_count"]) == 0,
        "old_label_set": observed_old == declared_old and bool(observed_old),
        "new_label_set": observed_new == declared_new and bool(observed_new),
        "label_partition": not (declared_old & declared_new),
        "new_samples": bool(new_counts)
        and min(new_counts.values()) >= int(data_rules["min_new_samples_per_intent"]),
        "new_validation_samples": min(
            int(value) for value in data["new_intent_evaluation_counts"].values()
        )
        >= int(data_rules.get("min_validation_samples_per_new_intent", 1)),
        "train_evaluation_disjoint": int(data["train_evaluation_overlap_count"]) == 0,
        "future_calibration": int(data["calibration"]["future_intent_samples"]) == 0,
        "threshold_order": data["calibration"]["threshold_locked_before_evaluation"] is True,
    }


class FrozenPromotionGate:
    """Reusable generic gate backed by an immutable, hash-verified policy."""

    def __init__(
        self,
        policy_path: str | Path,
        *,
        allow_development_evidence: bool = False,
        allow_development_stage: bool | None = None,
    ):
        self.policy_path = Path(policy_path)
        self.envelope = load_frozen_policy(self.policy_path)
        if allow_development_stage is not None:
            allow_development_evidence = bool(allow_development_stage)
        self.allow_development_evidence = allow_development_evidence

    def validate_training_input(self, input_dir: str | Path) -> dict[str, Any]:
        """Run G1 before the trainer can consume GPU resources."""
        root = Path(input_dir)
        manifest = _load_json(root / "promotion_data_manifest.json")
        required = {
            "champion_version",
            "candidate_version",
            "comparison_id",
            "expected_schema_version",
            "observed_schema_version",
            "schema_valid",
            "duplicate_count",
            "leakage_count",
            "unconfirmed_intent_samples",
            "old_intents",
            "new_intents",
            "new_intent_train_counts",
            "new_intent_validation_counts",
            "training_validation_overlap_count",
            "artifact_sha256",
            "training_policy_sha256",
        }
        missing = sorted(required - set(manifest))
        if missing:
            raise PromotionProtocolError(
                "promotion data manifest is missing: " + ", ".join(missing)
            )
        policy = self.envelope["policy"]
        old_intents = [str(value) for value in manifest["old_intents"]]
        new_intents = [str(value) for value in manifest["new_intents"]]
        new_counts = {
            str(key): int(value) for key, value in manifest["new_intent_train_counts"].items()
        }
        new_validation_counts = {
            str(key): int(value) for key, value in manifest["new_intent_validation_counts"].items()
        }
        schema = _load_json(root / "label_schema.json")
        schema_intents = [
            str(item["name"]) if isinstance(item, dict) else str(item)
            for item in schema.get("intents", [])
        ]
        parent = _load_json(root / "parent_model.json")
        parent_intents = {str(value) for value in parent.get("supported_intents", old_intents)}
        data_rules = policy["data_gate"]
        declared_hashes = manifest["artifact_sha256"]
        required_artifacts = (
            "train.jsonl",
            "validation.jsonl",
            "replay.jsonl",
            "label_schema.json",
            "parent_model.json",
            "training_config.yaml",
        )
        artifact_checks = {
            name: name in declared_hashes
            and (root / name).is_file()
            and _file_sha256(root / name) == str(declared_hashes[name])
            for name in required_artifacts
        }
        split_summary = _training_split_summary(root, set(new_intents))
        checks = {
            "champion_parent": str(parent.get("model_version"))
            == str(manifest["champion_version"]),
            "schema_valid": manifest["schema_valid"] is True,
            "schema_version": manifest["observed_schema_version"]
            == manifest["expected_schema_version"]
            == schema.get("schema_version"),
            "duplicates": int(manifest["duplicate_count"]) == 0,
            "leakage": int(manifest["leakage_count"]) == 0,
            "unconfirmed_samples": int(manifest["unconfirmed_intent_samples"]) == 0,
            "old_label_set": len(old_intents) == len(set(old_intents))
            and set(old_intents) == parent_intents,
            "new_label_set": bool(new_intents) and len(new_intents) == len(set(new_intents)),
            "label_partition": not (set(old_intents) & set(new_intents))
            and set(schema_intents) == set(old_intents) | set(new_intents),
            "new_sample_counts": set(new_counts) == set(new_intents)
            and bool(new_counts)
            and min(new_counts.values()) >= int(data_rules["min_new_samples_per_intent"]),
            "declared_new_train_counts": new_counts == split_summary["new_train_counts"],
            "split_sample_ids": split_summary["all_rows_have_sample_ids"],
            "split_sample_ids_unique": split_summary["sample_ids_unique"],
            "train_validation_disjoint": split_summary["overlap_count"] == 0
            and int(manifest["training_validation_overlap_count"]) == 0,
            "declared_split_overlap": int(manifest["training_validation_overlap_count"])
            == split_summary["overlap_count"],
            "new_validation_counts": new_validation_counts == split_summary["new_validation_counts"]
            and set(new_validation_counts) == set(new_intents)
            and bool(new_validation_counts)
            and min(new_validation_counts.values())
            >= int(data_rules.get("min_validation_samples_per_new_intent", 1)),
            **{f"artifact:{name}": passed for name, passed in artifact_checks.items()},
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise PromotionProtocolError("pre-training data gate failed: " + ", ".join(failed))
        return {
            "accepted": True,
            "comparison_id": (f"{manifest['champion_version']}--{manifest['candidate_version']}"),
            "policy_id": policy["policy_id"],
            "policy_sha256": self.envelope["policy_sha256"],
            "checks": checks,
            "input_artifact_sha256": {
                name: str(declared_hashes[name]) for name in required_artifacts
            },
        }

    def evaluate(self, evidence_dir: str | Path) -> PromotionDecision:
        evidence = PromotionEvidence.load(evidence_dir)
        return evaluate_frozen_policy(
            self.envelope,
            evidence,
            allow_development_evidence=self.allow_development_evidence,
        )


class DevelopmentDataGate(FrozenPromotionGate):
    """Stage-1 data preflight using the draft policy before GPU training."""

    def __init__(self, draft: dict[str, Any]):
        policy = {
            "policy_id": draft["policy_id"],
            "status": "development",
            "scope": "generic_label_set_comparison",
            "data_gate": draft["data_gate"],
        }
        self.policy_path = None
        self.envelope = {
            "policy": policy,
            "policy_sha256": _canonical_hash(policy),
        }
        self.allow_development_evidence = True

    def evaluate(self, evidence_dir: str | Path) -> PromotionDecision:
        raise PromotionProtocolError("development data gate can only run pre-training validation")


def _training_split_summary(root: Path, new_intents: set[str]) -> dict[str, Any]:
    train_rows = [
        *_load_jsonl(root / "train.jsonl"),
        *_load_jsonl(root / "replay.jsonl", allow_empty=True),
    ]
    validation_rows = _load_jsonl(root / "validation.jsonl")

    def sample_id(row: dict[str, Any]) -> str | None:
        for field in ("sample_id", "source_sample_id", "event_id", "id"):
            if field in row and str(row[field]).strip():
                return str(row[field])
        return None

    train_ids = [sample_id(row) for row in train_rows]
    validation_ids = [sample_id(row) for row in validation_rows]
    all_rows_have_ids = all(item is not None for item in train_ids + validation_ids)
    training_id_set = {item for item in train_ids if item is not None}
    validation_id_set = {item for item in validation_ids if item is not None}
    counts = {label: 0 for label in sorted(new_intents)}
    train_counts = {label: 0 for label in sorted(new_intents)}
    for row in train_rows:
        label = row.get("label", row.get("true_label"))
        if label is not None and str(label) in train_counts:
            train_counts[str(label)] += 1
    for row in validation_rows:
        label = row.get("label", row.get("true_label"))
        if label is not None and str(label) in counts:
            counts[str(label)] += 1
    return {
        "all_rows_have_sample_ids": all_rows_have_ids,
        "sample_ids_unique": len(train_ids) == len(training_id_set)
        and len(validation_ids) == len(validation_id_set),
        "overlap_count": len(training_id_set & validation_id_set),
        "new_train_counts": train_counts,
        "new_validation_counts": counts,
    }
