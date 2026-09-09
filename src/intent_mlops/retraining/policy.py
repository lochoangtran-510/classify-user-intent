from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from intent_mlops.retraining.evidence import (
    RetrainEvidence,
    RetrainProtocolError,
    canonical_sha256,
)


class RetrainAction(StrEnum):
    NO_ACTION = "NO_ACTION"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    ACCUMULATE_ONLY = "ACCUMULATE_ONLY"
    CALIBRATION_REQUEST = "CALIBRATION_REQUEST"
    RETRAIN_REQUEST = "RETRAIN_REQUEST"


@dataclass(frozen=True)
class RetrainDecision:
    decision_id: str
    decided_at: str
    action: RetrainAction
    champion_version: str
    dataset_version: str
    window_id: str
    policy_id: str
    policy_sha256: str
    evidence_sha256: str
    retrain_payload_sha256: str
    reason_codes: tuple[str, ...]
    conditions: dict[str, bool]
    facts: dict[str, Any]
    output: dict[str, Any]

    @property
    def decision_sha256(self) -> str:
        return canonical_sha256(self.to_dict(include_hash=False))

    def to_dict(self, *, include_hash: bool = True) -> dict[str, Any]:
        value = {
            "decision_id": self.decision_id,
            "decided_at": self.decided_at,
            "action": self.action,
            "champion_version": self.champion_version,
            "dataset_version": self.dataset_version,
            "window_id": self.window_id,
            "policy_id": self.policy_id,
            "policy_sha256": self.policy_sha256,
            "evidence_sha256": self.evidence_sha256,
            "retrain_payload_sha256": self.retrain_payload_sha256,
            "reason_codes": list(self.reason_codes),
            "conditions": self.conditions,
            "facts": self.facts,
            "output": self.output,
        }
        if include_hash:
            value["decision_sha256"] = canonical_sha256(value)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> RetrainDecision:
        declared_hash = value.get("decision_sha256")
        unhashed = {key: item for key, item in value.items() if key != "decision_sha256"}
        if declared_hash != canonical_sha256(unhashed):
            raise RetrainProtocolError("retrain decision hash is invalid")
        try:
            return cls(
                decision_id=str(value["decision_id"]),
                decided_at=str(value["decided_at"]),
                action=RetrainAction(value["action"]),
                champion_version=str(value["champion_version"]),
                dataset_version=str(value["dataset_version"]),
                window_id=str(value["window_id"]),
                policy_id=str(value["policy_id"]),
                policy_sha256=str(value["policy_sha256"]),
                evidence_sha256=str(value["evidence_sha256"]),
                retrain_payload_sha256=str(value["retrain_payload_sha256"]),
                reason_codes=tuple(str(item) for item in value["reason_codes"]),
                conditions={str(key): bool(item) for key, item in value["conditions"].items()},
                facts=dict(value["facts"]),
                output=dict(value["output"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RetrainProtocolError("retrain decision fields are invalid") from exc


class FrozenRetrainPolicy:
    """Hash-verified task-free retrain controller.

    The controller deliberately accepts no benchmark transition/stage. Development
    and confirmatory episode identifiers belong to the offline scoring layer.
    """

    def __init__(self, policy_path: str | Path):
        self.policy_path = Path(policy_path)
        self.envelope = load_frozen_retrain_policy(self.policy_path)

    @classmethod
    def from_policy(cls, policy: dict[str, Any]) -> FrozenRetrainPolicy:
        """Build an in-memory controller for offline sensitivity simulation."""
        if policy.get("status") != "frozen" or policy.get("scope") != "task_free_stream":
            raise RetrainProtocolError("a frozen task-free retrain policy is required")
        instance = cls.__new__(cls)
        instance.policy_path = None
        instance.envelope = {
            "policy": policy,
            "policy_sha256": canonical_sha256(policy),
        }
        return instance

    def decide(
        self,
        evidence: RetrainEvidence,
        *,
        decided_at: str | None = None,
    ) -> RetrainDecision:
        policy = self.envelope["policy"]
        selected = policy["selected"]
        if evidence.request_count != int(selected["window_size"]):
            raise RetrainProtocolError(
                "retrain evidence does not use the frozen monitoring window size"
            )
        performance = policy["performance"]
        traffic = policy["traffic_estimation"]
        recalibration = policy["recalibration_trigger"]
        counts = evidence.samples_per_new_intent
        min_samples = int(selected["min_train_samples_per_new_intent"])
        ready_intents = sorted(label for label, count in counts.items() if count >= min_samples)
        ready_sample_count = sum(counts[label] for label in ready_intents)
        data_ready = bool(ready_intents) and ready_sample_count >= int(
            selected["min_total_new_train_samples"]
        )
        sustained_alert = evidence.consecutive_alert_windows >= int(
            selected["alert_persistence_windows"]
        )
        unsupported = evidence.estimate_unsupported_traffic(confidence=float(traffic["confidence"]))
        traffic_statistic = None
        if unsupported is not None:
            statistic_name = str(traffic.get("decision_statistic", "lower"))
            if statistic_name not in {"point", "lower"}:
                raise RetrainProtocolError("traffic decision_statistic must be point or lower")
            traffic_statistic = float(getattr(unsupported, statistic_name))
        enough_traffic_audit = unsupported is not None and unsupported.audit_samples >= int(
            traffic["min_random_audit_reviews"]
        )
        traffic_impact = (
            enough_traffic_audit
            and traffic_statistic is not None
            and traffic_statistic >= float(selected["unsupported_traffic_threshold"])
        )
        performance_degraded = (
            bool(performance["enabled"])
            and evidence.performance_delta_lcb is not None
            and evidence.performance_delta_lcb < -float(performance["max_known_macro_f1_drop"])
        )
        ready_ages = {label: evidence.new_intent_age_windows[label] for label in ready_intents}
        oldest_ready_age = max(ready_ages.values(), default=0)
        max_wait_reached = bool(ready_intents) and oldest_ready_age >= int(
            selected["max_ready_wait_windows"]
        )
        retrain_signal = traffic_impact or performance_degraded or max_wait_reached
        retrain_evidence_ready = data_ready and retrain_signal
        enough_audit = len(evidence.audit_reviews) >= int(recalibration["min_random_audit_reviews"])
        known_fraction = evidence.audit_known_fraction
        known_accuracy = evidence.audit_known_accuracy
        calibration_issue = (
            sustained_alert
            and not retrain_evidence_ready
            and enough_audit
            and known_fraction is not None
            and known_fraction >= float(recalibration["min_existing_intent_fraction"])
            and known_accuracy is not None
            and known_accuracy >= float(recalibration["min_known_accuracy"])
        )
        cooldown_satisfied = evidence.requests_since_last_retrain >= int(
            selected["min_requests_since_last_retrain"]
        ) and evidence.windows_since_last_retrain >= int(selected["cooldown_windows"])
        duplicate_failed_evidence = (
            evidence.last_failed_payload_sha256 is not None
            and evidence.last_failed_payload_sha256 == evidence.retrain_payload_sha256
        )
        operational_guards = (
            cooldown_satisfied
            and not evidence.candidate_in_flight
            and evidence.training_budget_available
            and not duplicate_failed_evidence
        )

        reason_codes: list[str] = []
        output: dict[str, Any] = {}
        if retrain_evidence_ready:
            reason_codes.extend(("DATA_READY", "SUFFICIENT_NEW_TRAIN_DATA"))
            if traffic_impact:
                reason_codes.append("UNSUPPORTED_TRAFFIC_IMPACT")
            if performance_degraded:
                reason_codes.append("CONFIRMED_KNOWN_PERFORMANCE_DEGRADATION")
            if max_wait_reached:
                reason_codes.append("READY_INTENT_MAX_WAIT_REACHED")
            if evidence.candidate_in_flight:
                action = RetrainAction.ACCUMULATE_ONLY
                reason_codes.append("CANDIDATE_IN_FLIGHT")
            elif not evidence.training_budget_available:
                action = RetrainAction.ACCUMULATE_ONLY
                reason_codes.append("TRAINING_BUDGET_UNAVAILABLE")
            elif duplicate_failed_evidence:
                action = RetrainAction.ACCUMULATE_ONLY
                reason_codes.append("UNCHANGED_FAILED_EVIDENCE")
            elif not cooldown_satisfied:
                action = RetrainAction.ACCUMULATE_ONLY
                reason_codes.append("RETRAIN_COOLDOWN_ACTIVE")
            else:
                action = RetrainAction.RETRAIN_REQUEST
                reason_codes.append("RETRAIN_GUARDS_PASSED")
                output = {
                    "dataset_version_to_build": _next_dataset_version(evidence.dataset_version),
                    "selected_new_intents": ready_intents,
                    "required_pre_training_gate": "G1_data",
                }
        elif calibration_issue:
            action = RetrainAction.CALIBRATION_REQUEST
            reason_codes.extend(("SUSTAINED_SCORE_ANOMALY", "KNOWN_CLASSIFICATION_STABLE"))
            output = {
                "candidate_type": "ood_threshold",
                "requires_held_out_calibration_gate": True,
            }
        elif sustained_alert:
            action = RetrainAction.REVIEW_REQUIRED
            reason_codes.append("SUSTAINED_MONITORING_ANOMALY")
            if not enough_audit:
                reason_codes.append("RANDOM_AUDIT_EVIDENCE_REQUIRED")
            output = {
                "review_budget": int(selected["review_budget_per_window"]),
                "audit_fraction": float(policy["review"]["audit_fraction"]),
            }
        elif data_ready:
            action = RetrainAction.ACCUMULATE_ONLY
            reason_codes.append("WAITING_FOR_IMPACT_PERFORMANCE_OR_MAX_WAIT")
        else:
            action = RetrainAction.NO_ACTION
            reason_codes.append("NO_SUSTAINED_OR_CONFIRMED_TRIGGER")

        conditions = {
            "sustained_monitoring_alert": sustained_alert,
            "data_ready": data_ready,
            "traffic_impact": traffic_impact,
            "performance_degraded": performance_degraded,
            "max_wait_reached": max_wait_reached,
            "enough_random_audit": enough_audit,
            "enough_traffic_audit": enough_traffic_audit,
            "calibration_issue": calibration_issue,
            "cooldown_satisfied": cooldown_satisfied,
            "candidate_slot_available": not evidence.candidate_in_flight,
            "training_budget_available": evidence.training_budget_available,
            "new_evidence_since_failed_candidate": not duplicate_failed_evidence,
            "operational_guards_passed": operational_guards,
        }
        facts = {
            "request_count": evidence.request_count,
            "suspicious_request_count": evidence.suspicious_request_count,
            "suspicious_rate": evidence.suspicious_rate,
            "oos_rate": evidence.oos_rate,
            "low_conf_rate": evidence.low_conf_rate,
            "consecutive_alert_windows": evidence.consecutive_alert_windows,
            "window_reviewed_samples": len(evidence.window_reviews),
            "accumulated_new_intent_samples": len(evidence.new_intent_reviews),
            "random_audit_samples": len(evidence.audit_reviews),
            "audit_known_fraction": known_fraction,
            "audit_known_accuracy": known_accuracy,
            "confirmed_new_intents": len(counts),
            "ready_new_intents": len(ready_intents),
            "ready_new_samples": ready_sample_count,
            "samples_per_new_intent": counts,
            "ready_intent_age_windows": ready_ages,
            "oldest_ready_intent_age_windows": oldest_ready_age,
            "unsupported_traffic": (unsupported.to_dict() if unsupported is not None else None),
            "unsupported_traffic_decision_statistic": traffic_statistic,
            "performance_delta_lcb": evidence.performance_delta_lcb,
            "monitoring_baseline_sha256": evidence.monitoring_baseline_sha256,
            "training_policy_sha256": evidence.training_policy_sha256,
        }
        timestamp = decided_at or datetime.now(UTC).isoformat()
        decision_id = f"retrain-{evidence.window_id}-{evidence.retrain_payload_sha256[:12]}"
        return RetrainDecision(
            decision_id=decision_id,
            decided_at=timestamp,
            action=action,
            champion_version=evidence.champion_version,
            dataset_version=evidence.dataset_version,
            window_id=evidence.window_id,
            policy_id=str(policy["policy_id"]),
            policy_sha256=str(self.envelope["policy_sha256"]),
            evidence_sha256=evidence.evidence_sha256,
            retrain_payload_sha256=evidence.retrain_payload_sha256,
            reason_codes=tuple(reason_codes),
            conditions=conditions,
            facts=facts,
            output=output,
        )


class DevelopmentRetrainPolicy(FrozenRetrainPolicy):
    """Explicitly unfrozen controller for Stage-1 development evidence only."""

    def __init__(self, draft: dict[str, Any], selected: dict[str, Any]):
        if set(selected) != set(draft["sensitivity"]):
            raise RetrainProtocolError("development selection must cover the complete grid")
        if any(value not in draft["sensitivity"][key] for key, value in selected.items()):
            raise RetrainProtocolError("development selection is outside the research grid")
        policy = {
            key: value for key, value in draft.items()
            if key not in {"sensitivity", "simulation", "development_protocol"}
        }
        policy.update(status="development", scope="task_free_stream", selected=dict(selected))
        self.policy_path = None
        self.envelope = {"policy": policy, "policy_sha256": canonical_sha256(policy)}


class FixedStagePolicy:
    """No-monitoring baseline used only for comparison in the thesis."""

    policy_id = "fixed-stage-baseline-v1"
    policy_sha256 = canonical_sha256(
        {"policy_id": policy_id, "rule": "retrain_when_stage_dataset_is_complete"}
    )

    def decide(
        self,
        evidence: RetrainEvidence,
        *,
        stage_dataset_complete: bool,
        benchmark_episode: str | None = None,
        decided_at: str | None = None,
    ) -> RetrainDecision:
        if not stage_dataset_complete:
            action = RetrainAction.NO_ACTION
            reasons = ("FIXED_STAGE_NOT_COMPLETE",)
            output: dict[str, Any] = {}
        elif evidence.candidate_in_flight:
            action = RetrainAction.ACCUMULATE_ONLY
            reasons = ("FIXED_STAGE_COMPLETE", "CANDIDATE_IN_FLIGHT")
            output = {}
        else:
            action = RetrainAction.RETRAIN_REQUEST
            reasons = ("FIXED_STAGE_COMPLETE",)
            output = {
                "dataset_version_to_build": _next_dataset_version(evidence.dataset_version),
                "required_pre_training_gate": "G1_data",
            }
        return RetrainDecision(
            decision_id=(f"fixed-{evidence.window_id}-{evidence.retrain_payload_sha256[:12]}"),
            decided_at=decided_at or datetime.now(UTC).isoformat(),
            action=action,
            champion_version=evidence.champion_version,
            dataset_version=evidence.dataset_version,
            window_id=evidence.window_id,
            policy_id=self.policy_id,
            policy_sha256=self.policy_sha256,
            evidence_sha256=evidence.evidence_sha256,
            retrain_payload_sha256=evidence.retrain_payload_sha256,
            reason_codes=reasons,
            conditions={"stage_dataset_complete": stage_dataset_complete},
            facts={
                "baseline_policy": True,
                "benchmark_episode": benchmark_episode,
                "monitoring_signals_used": False,
            },
            output=output,
        )


def build_retrain_sensitivity_report(
    draft: dict[str, Any], observations: list[dict[str, Any]]
) -> dict[str, Any]:
    if not observations:
        raise RetrainProtocolError("Stage-1 sensitivity observations are required")
    grids = draft["sensitivity"]
    analyzed: dict[str, list[Any]] = {name: [] for name in grids}
    normalized: list[dict[str, Any]] = []
    for index, observation in enumerate(observations):
        if not isinstance(observation, dict):
            raise RetrainProtocolError(f"sensitivity row {index} must be an object")
        row = dict(observation)
        for name, allowed in grids.items():
            if name not in row:
                continue
            if row[name] not in allowed:
                raise RetrainProtocolError(
                    f"sensitivity row {index} has unanalyzed {name}={row[name]}"
                )
            if row[name] not in analyzed[name]:
                analyzed[name].append(row[name])
        normalized.append(row)
    missing = [name for name, values in analyzed.items() if not values]
    if missing:
        raise RetrainProtocolError("sensitivity evidence does not cover: " + ", ".join(missing))
    report = {
        "report_version": "2.0",
        "policy_id": draft["policy_id"],
        "development_protocol": draft.get("development_protocol", "hidden-boundary-stage1"),
        "observation_count": len(normalized),
        "analyzed_values": {name: sorted(values) for name, values in analyzed.items()},
        "observations": normalized,
    }
    report["report_sha256"] = canonical_sha256(report)
    return report


def freeze_retrain_policy(
    draft: dict[str, Any],
    sensitivity_report: dict[str, Any],
    selection: dict[str, Any],
    *,
    frozen_at: str,
) -> dict[str, Any]:
    if sensitivity_report.get("policy_id") != draft.get("policy_id"):
        raise RetrainProtocolError("sensitivity report belongs to another policy")
    unhashed = {key: value for key, value in sensitivity_report.items() if key != "report_sha256"}
    if sensitivity_report.get("report_sha256") != canonical_sha256(unhashed):
        raise RetrainProtocolError("retrain sensitivity report hash is invalid")
    selected = selection.get("selected")
    if not isinstance(selected, dict):
        raise RetrainProtocolError("retrain policy selection is missing")
    required = set(draft["sensitivity"])
    missing = sorted(required - set(selected))
    if missing or any(selected.get(name) is None for name in required):
        raise RetrainProtocolError(
            "retrain policy selection is incomplete: " + ", ".join(missing or sorted(required))
        )
    analyzed = sensitivity_report["analyzed_values"]
    for name in sorted(required):
        if selected[name] not in draft["sensitivity"][name]:
            raise RetrainProtocolError(f"selected {name} is outside the draft grid")
        if selected[name] not in analyzed[name]:
            raise RetrainProtocolError(f"selected {name} was not analyzed")
    exact_observations = [
        row
        for row in sensitivity_report["observations"]
        if all(row.get(name) == selected[name] for name in required)
    ]
    if not exact_observations:
        raise RetrainProtocolError(
            "the exact selected retrain-policy combination was not simulated"
        )
    readiness_fields = {
        "min_train_samples_per_new_intent",
        "min_total_new_train_samples",
    }
    promotion_observations = [
        row
        for row in sensitivity_report["observations"]
        if all(row.get(name) == selected[name] for name in readiness_fields)
        and row.get("promotion_passed") is True
    ]
    if not promotion_observations:
        raise RetrainProtocolError(
            "selected data-readiness settings have no passing GPU promotion result"
        )
    policy = {
        "policy_schema_version": "2.0",
        "policy_id": draft["policy_id"],
        "status": "frozen",
        "scope": "task_free_stream",
        "frozen_at": frozen_at,
        "source_sensitivity_sha256": sensitivity_report["report_sha256"],
        "selected": {name: selected[name] for name in sorted(required)},
        "monitoring": dict(draft["monitoring"]),
        "review": dict(draft["review"]),
        "traffic_estimation": dict(draft["traffic_estimation"]),
        "performance": dict(draft["performance"]),
        "recalibration_trigger": dict(draft["recalibration_trigger"]),
        "calibration_gate": dict(draft["calibration_gate"]),
        "data_gate": dict(draft["data_gate"]),
    }
    return {"policy": policy, "policy_sha256": canonical_sha256(policy)}


def load_frozen_retrain_policy(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrainProtocolError("invalid frozen retrain policy") from exc
    policy = value.get("policy") if isinstance(value, dict) else None
    if (
        not isinstance(policy, dict)
        or policy.get("status") != "frozen"
        or policy.get("scope") != "task_free_stream"
    ):
        raise RetrainProtocolError("a frozen retrain policy is required")
    if value.get("policy_sha256") != canonical_sha256(policy):
        raise RetrainProtocolError("frozen retrain policy hash is invalid")
    return value


def _next_dataset_version(current: str) -> str:
    return f"{current}-next"
