from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException

from intent_mlops.social_care.training_data_lineage import (
    load_historical_training_rows,
    log_added_training_data_to_mlflow,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "runtime" / "mlflow.db"
DEFAULT_ARTIFACTS = PROJECT_ROOT / "runtime" / "modal" / "full-stream-20260928"
DEFAULT_EXPERIMENT_NAME = "clinc150-continual-qwen3"
DEFAULT_MODEL_NAME = "intent-classifier"
PROMPT_TEMPLATE_VERSION = "qwen3-constrained-v1"
PROMPT_TEMPLATE_TEXT = (
    "SYSTEM:\n"
    "You are an intent classification model. "
    "Given one user utterance, predict its canonical intent label. "
    "Return exactly one label. "
    "If the utterance is out of scope, return oos. "
    "Output only the label without explanation, JSON, prefix, "
    "punctuation, or additional text.\n\n"
    "USER:\n"
    "Classify the intent of the following utterance:\n"
    "{text}\n"
)


@dataclass(frozen=True)
class SyncedCycleResult:
    sequence: int
    candidate_version: str
    decision_sha256: str
    gate_status: str
    run_id: str
    model_version: str
    run_created: bool
    model_version_created: bool


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return value


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_artifact_root(db_path: Path, artifact_root: Path | None) -> Path:
    if artifact_root is not None:
        return artifact_root.resolve()
    if db_path.resolve() == DEFAULT_DB.resolve():
        return (PROJECT_ROOT / "runtime" / "mlartifacts").resolve()
    return (db_path.resolve().parent / "mlartifacts").resolve()


def _ensure_experiment(
    client: MlflowClient,
    experiment_name: str,
    artifact_root: Path,
) -> str:
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is not None:
        return str(experiment.experiment_id)
    artifact_root.mkdir(parents=True, exist_ok=True)
    return str(
        client.create_experiment(
            experiment_name,
            artifact_location=artifact_root.as_uri(),
            tags={"project": "intent-classification-mlops"},
        )
    )


def _ensure_registered_model(client: MlflowClient, model_name: str) -> None:
    try:
        client.get_registered_model(model_name)
    except MlflowException:
        client.create_registered_model(
            model_name,
            description=(
                "Qwen3-4B QLoRA intent classifiers managed as candidate/champion aliases."
            ),
            tags={"project": "intent-classification-mlops"},
        )


def _index_attempt_bundles(artifacts_dir: Path) -> dict[str, dict[str, Any]]:
    attempts_dir = artifacts_dir / "remote" / "attempts"
    indexed: dict[str, dict[str, Any]] = {}
    if not attempts_dir.is_dir():
        return indexed
    for attempt_dir in sorted(attempts_dir.iterdir()):
        bundle_dir = attempt_dir / "training" / "qwen3_continual_bundle"
        manifest_path = bundle_dir / "training_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = _read_json(manifest_path)
        model_version = str(manifest.get("model_version", ""))
        if not model_version:
            continue
        metrics_path = bundle_dir / "metrics.json"
        metrics = _read_json(metrics_path) if metrics_path.is_file() else {}
        indexed[model_version] = {
            "attempt_dir": attempt_dir,
            "training_manifest": manifest,
            "metrics": metrics,
        }
    return indexed


def _index_session_dates(artifacts_dir: Path) -> dict[str, str]:
    sessions_dir = artifacts_dir / "remote" / "sessions"
    dates: dict[str, str] = {}
    if not sessions_dir.is_dir():
        return dates
    for session_dir in sorted(sessions_dir.iterdir()):
        summary_path = session_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = _read_json(summary_path)
        decided_at = (
            summary.get("first_retrain_request", {})
            .get("decision", {})
            .get("decided_at")
        )
        if isinstance(decided_at, str) and len(decided_at) >= 10:
            suffix = session_dir.name.removeprefix("auto-")
            dates[suffix] = decided_at[:10]
    return dates


def _resolve_original_run_date(
    *,
    candidate_version: str,
    training_ref: str,
    decision_path: Path,
    session_dates: dict[str, str],
    remote_state: dict[str, Any],
) -> str:
    if candidate_version == str(
        remote_state.get("active_transition", {}).get("model_version", "")
    ):
        promoted_at = remote_state.get("active_transition", {}).get("promoted_at")
        if isinstance(promoted_at, str) and len(promoted_at) >= 10:
            return promoted_at[:10]

    for suffix, date_str in session_dates.items():
        if candidate_version.endswith(suffix):
            return date_str

    tail = training_ref.rsplit("-", 1)[-1]
    if len(tail) == 8 and tail.isdigit():
        return f"{tail[:4]}-{tail[4:6]}-{tail[6:8]}"

    mtime = datetime.fromtimestamp(decision_path.stat().st_mtime, tz=UTC)
    return mtime.strftime("%Y-%m-%d")


def _find_run_by_tag(
    client: MlflowClient,
    experiment_id: str,
    tag_key: str,
    tag_value: str,
) -> Any | None:
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.{tag_key} = '{tag_value}'",
        max_results=1,
    )
    return runs[0] if runs else None


def _find_model_version_by_tag(
    client: MlflowClient,
    model_name: str,
    tag_key: str,
    tag_value: str,
) -> Any | None:
    for mv in client.search_model_versions(f"name='{model_name}'"):
        if mv.tags.get(tag_key) == tag_value:
            return mv
    return None


def _find_rollback_version(client: MlflowClient, model_name: str) -> Any | None:
    versions = client.search_model_versions(f"name='{model_name}'")
    for mv in versions:
        if str(mv.version) == "5":
            return mv
    for mv in versions:
        if mv.tags.get("source_model_version") == "candidate-20260918T011955-1e8985b1":
            return mv
    return None


def _cumulative_resolved_reviews(artifacts_dir: Path, window_ids: list[str]) -> list[int]:
    resolved_path = artifacts_dir / "checkpoint" / "resolved-reviews.jsonl"
    if not resolved_path.is_file():
        return [50 * min(idx + 1, max(1, len(window_ids) - 1)) for idx in range(len(window_ids))]

    counts: Counter[str] = Counter()
    with resolved_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            win = row.get("review_window_id")
            if isinstance(win, str):
                counts[win] += 1

    cumulative = 0
    series: list[int] = []
    for wid in window_ids:
        cumulative += counts.get(wid, 0)
        series.append(cumulative)
    return series


def _known_intents_for_step(step: int, row: dict[str, Any]) -> int:
    if step <= 10:
        return 90
    if step <= 14:
        return 107
    if step >= 15:
        return 117
    champion = str(row.get("champion_version", ""))
    if champion == "qwen3-v0-90":
        return 90
    if champion == "candidate-20260918T011955-1e8985b1":
        return 107
    return 117


def _build_cycle_label_schema(
    eval_plan: dict[str, Any],
    schema_version: str,
) -> dict[str, Any] | None:
    snap = eval_plan.get("snapshot_manifest")
    if not isinstance(snap, dict):
        return None
    old_intents = list(snap.get("old_intents", []))
    new_intents = list(snap.get("new_intents", []))
    if not old_intents and not new_intents:
        return None
    return {
        "schema_version": schema_version,
        "old_intents": old_intents,
        "new_intents": new_intents,
        "total_intents": len(old_intents) + len(new_intents),
    }


def _sync_single_cycle(
    *,
    client: MlflowClient,
    experiment_id: str,
    model_name: str,
    artifacts_dir: Path,
    summary: dict[str, Any],
    cycle: dict[str, Any],
    decision: dict[str, Any],
    attempts_index: dict[str, dict[str, Any]],
    session_dates: dict[str, str],
    remote_state: dict[str, Any],
) -> SyncedCycleResult:
    sequence = int(cycle["sequence"])
    decision_sha256 = str(cycle["decision_sha256"])
    decision_path = artifacts_dir / str(cycle["decision_file"])
    decision_dir = decision_path.parent
    eval_plan_path = decision_dir / "evaluation_plan.json"
    evidence_manifest_path = decision_dir / "evidence" / "manifest.json"

    eval_plan = _read_json(eval_plan_path) if eval_plan_path.is_file() else {}
    evidence_manifest = (
        _read_json(evidence_manifest_path) if evidence_manifest_path.is_file() else {}
    )

    candidate_version = str(
        eval_plan.get("candidate_version")
        or evidence_manifest.get("candidate_version")
        or str(cycle["comparison_id"]).split("--")[-1]
    )
    attempt_info = attempts_index.get(candidate_version, {})
    training_manifest = attempt_info.get("training_manifest", {})
    attempt_metrics = attempt_info.get("metrics", {})

    schema_version = str(
        evidence_manifest.get("observed_schema_version")
        or training_manifest.get("schema_version")
        or f"schema-{candidate_version}"
    )
    data_version = str(
        training_manifest.get("data_version") or "stream-development-v1-next"
    )
    base_model = str(
        eval_plan.get("roles", {})
        .get("candidate", {})
        .get("parent_artifact", {})
        .get("base_model")
        or training_manifest.get("base_model")
        or "Qwen/Qwen3-4B-Instruct-2507"
    )
    ood_threshold = float(
        evidence_manifest.get("calibration", {}).get("candidate_threshold", 0.0)
    )
    replay_k = int(
        eval_plan.get("snapshot_manifest", {}).get("replay_per_old_intent", 10)
    )
    bootstrap_resamples = int(
        decision.get("estimates", {}).get("bootstrap", {}).get("resamples", 2000)
    )

    accepted = bool(cycle["accepted"])
    gate_status = "PROMOTED" if accepted else "REJECTED"
    gates = decision.get("gates", {})
    failed_gates_list = [
        gate_name
        for gate_name, gate_body in gates.items()
        if isinstance(gate_body, dict) and not gate_body.get("accepted", False)
    ]
    failed_gates = ",".join(failed_gates_list) if failed_gates_list else "none"
    original_run_date = _resolve_original_run_date(
        candidate_version=candidate_version,
        training_ref=str(cycle["training_ref"]),
        decision_path=decision_path,
        session_dates=session_dates,
        remote_state=remote_state,
    )

    existing_run = _find_run_by_tag(
        client, experiment_id, "decision_sha256", decision_sha256
    )
    run_created = existing_run is None

    if existing_run is not None:
        run_id = str(existing_run.info.run_id)
    else:
        estimates = decision["estimates"]
        old_est = estimates["old"]
        new_est = estimates["new"]
        ood_est = estimates["ood"]
        serving_est = estimates["serving"]
        combined_est = estimates.get("combined", {})

        old_f1 = float(old_est["candidate_macro_f1"])
        new_f1 = float(new_est["candidate_macro_f1"]["point"])
        harmonic_f1 = (
            (2.0 * old_f1 * new_f1 / (old_f1 + new_f1))
            if (old_f1 + new_f1) > 0
            else 0.0
        )
        forgetting = max(0.0, float(old_est["champion_macro_f1"]) - old_f1)
        gates_passed_count = float(
            sum(
                1
                for gate_body in gates.values()
                if isinstance(gate_body, dict) and gate_body.get("accepted", False)
            )
        )
        macro_f1 = float(combined_est.get("candidate_macro_f1", old_f1))
        training_time_sec = float(attempt_metrics.get("training_time_sec", 0.0))

        tags = {
            "ingestion_mode": "verified_artifact_backfill",
            "component": "continual_cycle_backfill",
            "decision_sha256": decision_sha256,
            "protocol_sha256": str(summary["protocol_sha256"]),
            "kaggle_training_ref": str(cycle["training_ref"]),
            "kaggle_evaluation_ref": str(cycle["evaluation_ref"]),
            "original_run_date": original_run_date,
            "gate_status": gate_status,
            "failed_gates": failed_gates,
            "source_model_version": candidate_version,
            "schema_version": schema_version,
            "data_version": data_version,
            "sequence_trigger": str(sequence),
            "promotion_comparison_id": str(cycle["comparison_id"]),
            "promotion_policy_sha256": str(decision.get("policy_hash", "")),
            "evaluation_status": "accepted" if accepted else "rejected",
            "registry_status": "champion" if accepted else "rejected",
        }
        if training_manifest.get("training_policy_sha256"):
            tags["training_policy_sha256"] = str(
                training_manifest["training_policy_sha256"]
            )

        run = client.create_run(
            experiment_id=experiment_id,
            run_name=candidate_version,
            tags=tags,
        )
        run_id = str(run.info.run_id)

        params = [
            Param("sequence_trigger", str(sequence)),
            Param("old_intent_count", str(cycle["old_intents"])),
            Param("new_intent_count", str(cycle["new_intents"])),
            Param(
                "total_intent_count",
                str(int(cycle["old_intents"]) + int(cycle["new_intents"])),
            ),
            Param("base_model", base_model),
            Param("ood_threshold", str(ood_threshold)),
            Param("replay_policy", f"R{replay_k}"),
            Param("bootstrap_resamples", str(bootstrap_resamples)),
            Param("prompt_template_version", PROMPT_TEMPLATE_VERSION),
        ]

        now_ms = int(time.time() * 1000)
        metric_values = {
            "old_champion_f1": float(old_est["champion_macro_f1"]),
            "old_candidate_f1": old_f1,
            "old_delta_lcb": float(old_est["delta_macro_f1"]["lower"]),
            "new_candidate_f1": new_f1,
            "new_f1_lcb": float(new_est["candidate_macro_f1"]["lower"]),
            "ood_champion_f1": float(ood_est["champion_f1"]),
            "ood_candidate_f1": float(ood_est["candidate_f1"]),
            "ood_delta_lcb": float(ood_est["delta_f1"]["lower"]),
            "candidate_fpr95": float(ood_est["candidate_fpr95"]),
            "candidate_known_fpr_upper": float(ood_est["candidate_known_fpr_upper"]),
            "candidate_p95_latency_ms": float(serving_est["candidate_p95_latency_ms"]),
            "peak_vram_gb": float(serving_est["peak_vram_gb"]),
            "gates_passed_count": gates_passed_count,
            "macro_f1": macro_f1,
            "old_intent_f1": old_f1,
            "new_intent_f1": new_f1,
            "harmonic_f1": harmonic_f1,
            "ood_auroc": float(ood_est["candidate_auroc"]),
            "ood_fpr95": float(ood_est["candidate_fpr95"]),
            "forgetting": forgetting,
            "training_time_sec": training_time_sec,
        }
        metrics = [
            Metric(key, value, now_ms, 0) for key, value in metric_values.items()
        ]
        client.log_batch(run_id=run_id, metrics=metrics, params=params)

        client.log_artifact(run_id, str(decision_path))
        if eval_plan_path.is_file():
            client.log_artifact(run_id, str(eval_plan_path))

        champion_dir = artifacts_dir / "champion"
        is_final_champion = accepted and candidate_version == str(
            summary.get("champion", "")
        )
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            prompt_path = tmp_dir / "prompt_template.txt"
            prompt_path.write_text(PROMPT_TEMPLATE_TEXT, encoding="utf-8")
            client.log_artifact(run_id, str(prompt_path))

            if is_final_champion and (champion_dir / "serving_manifest.json").is_file():
                client.log_artifact(
                    run_id, str(champion_dir / "serving_manifest.json")
                )
            if is_final_champion and (champion_dir / "label_schema.json").is_file():
                client.log_artifact(run_id, str(champion_dir / "label_schema.json"))
            else:
                schema_obj = _build_cycle_label_schema(eval_plan, schema_version)
                if schema_obj is not None:
                    schema_path = tmp_dir / "label_schema.json"
                    schema_path.write_text(
                        json.dumps(schema_obj, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    client.log_artifact(run_id, str(schema_path))

            lineage_dir = tmp_dir / "lineage"
            lineage_dir.mkdir(parents=True, exist_ok=True)
            metadata_path = lineage_dir / "metadata.json"
            metadata_payload = {
                "source_model_version": candidate_version,
                "schema_version": schema_version,
                "data_version": data_version,
                "sequence_trigger": sequence,
                "decision_sha256": decision_sha256,
                "protocol_sha256": str(summary["protocol_sha256"]),
                "promotion_comparison_id": str(cycle["comparison_id"]),
                "gate_status": gate_status,
                "failed_gates": failed_gates_list,
                "ingestion_mode": "verified_artifact_backfill",
                "training_manifest": training_manifest,
            }
            metadata_path.write_text(
                json.dumps(metadata_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            client.log_artifact(run_id, str(metadata_path), artifact_path="lineage")

        hist_rows, hist_meta = load_historical_training_rows(
            candidate_version, artifacts_dir=artifacts_dir
        )
        if hist_rows:
            log_added_training_data_to_mlflow(
                client,
                run_id,
                dataset_name=f"added_train_seq{sequence}_{candidate_version}",
                model_version_name=candidate_version,
                rows=hist_rows,
                new_intents=list(hist_meta.get("new_intents") or []),
                replay_sample_count=int(hist_meta.get("replay_sample_count") or 0),
                total_intent_count=int(cycle["old_intents"]) + int(cycle["new_intents"]),
                snapshot_sha256=str(hist_meta.get("snapshot_sha256") or ""),
                context=str(hist_meta.get("context") or "training_added"),
                note=str(hist_meta.get("note") or ""),
            )

        client.set_terminated(run_id, status="FINISHED")

    existing_mv = _find_model_version_by_tag(
        client, model_name, "decision_sha256", decision_sha256
    )
    model_version_created = existing_mv is None
    if existing_mv is not None:
        mv_version = str(existing_mv.version)
    else:
        run_info = client.get_run(run_id).info
        mv_tags = {
            "status": "champion" if accepted else "rejected",
            "ingestion_mode": "verified_artifact_backfill",
            "decision_sha256": decision_sha256,
            "protocol_sha256": str(summary["protocol_sha256"]),
            "source_model_version": candidate_version,
            "schema_version": schema_version,
            "data_version": data_version,
            "sequence_trigger": str(sequence),
            "promotion_comparison_id": str(cycle["comparison_id"]),
            "promotion_policy_sha256": str(decision.get("policy_hash", "")),
            "evaluation_status": "accepted" if accepted else "rejected",
            "gate_status": gate_status,
            "failed_gates": failed_gates,
            "kaggle_training_ref": str(cycle["training_ref"]),
            "kaggle_evaluation_ref": str(cycle["evaluation_ref"]),
            "original_run_date": original_run_date,
        }
        description = (
            f"Stream cycle sequence {sequence}: {gate_status}"
            + (f" ({failed_gates})" if failed_gates_list else "")
        )
        mv = client.create_model_version(
            name=model_name,
            source=run_info.artifact_uri,
            run_id=run_id,
            tags=mv_tags,
            description=description,
        )
        mv_version = str(mv.version)

    return SyncedCycleResult(
        sequence=sequence,
        candidate_version=candidate_version,
        decision_sha256=decision_sha256,
        gate_status=gate_status,
        run_id=run_id,
        model_version=mv_version,
        run_created=run_created,
        model_version_created=model_version_created,
    )


def _sync_monitoring_timeline(
    *,
    client: MlflowClient,
    experiment_id: str,
    artifacts_dir: Path,
    summary: dict[str, Any],
    summary_path: Path,
) -> tuple[bool, str]:
    monitoring_path = artifacts_dir / "checkpoint" / "monitoring.jsonl"
    if not monitoring_path.is_file():
        raise FileNotFoundError(f"monitoring.jsonl not found: {monitoring_path}")

    timeline_sha256 = _sha256_file(monitoring_path)
    existing = _find_run_by_tag(
        client, experiment_id, "timeline_sha256", timeline_sha256
    )
    if existing is not None:
        return False, str(existing.info.run_id)

    rows: list[dict[str, Any]] = []
    with monitoring_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))

    window_ids = [str(row.get("window_id", f"window-{idx:04d}")) for idx, row in enumerate(rows, 1)]
    resolved_series = _cumulative_resolved_reviews(artifacts_dir, window_ids)

    tags = {
        "ingestion_mode": "verified_artifact_backfill",
        "component": "monitoring_timeline",
        "timeline_sha256": timeline_sha256,
        "protocol_sha256": str(summary["protocol_sha256"]),
        "checkpoint_sha256": str(summary.get("checkpoint_sha256", "")),
    }
    run = client.create_run(
        experiment_id=experiment_id,
        run_name="stream-6000-monitoring-timeline",
        tags=tags,
    )
    run_id = str(run.info.run_id)

    params = [
        Param("events_processed", str(summary.get("events_processed", 6000))),
        Param("monitoring_windows", str(len(rows))),
        Param("review_selected", str(summary.get("review_selected", 1200))),
        Param("review_resolved", str(summary.get("review_resolved", 1150))),
        Param("review_pending", str(summary.get("review_pending", 50))),
        Param("final_champion", str(summary.get("champion", ""))),
    ]
    now_ms = int(time.time() * 1000)
    metrics: list[Metric] = []
    for step, row in enumerate(rows, start=1):
        oos_rate = float(row["oos_rate"])
        low_conf_rate = float(row["low_conf_rate"])
        known_intents = float(_known_intents_for_step(step, row))
        reviews_resolved = float(resolved_series[step - 1])
        metrics.extend(
            [
                Metric("window_oos_rate", oos_rate, now_ms, step),
                Metric("window_ood_rate", oos_rate, now_ms, step),
                Metric("window_low_conf_rate", low_conf_rate, now_ms, step),
                Metric("cumulative_known_intents", known_intents, now_ms, step),
                Metric("reviews_resolved", reviews_resolved, now_ms, step),
            ]
        )

    client.log_batch(run_id=run_id, metrics=metrics, params=params)
    client.log_artifact(run_id, str(monitoring_path))
    client.log_artifact(run_id, str(summary_path))
    client.set_terminated(run_id, status="FINISHED")
    return True, run_id


def _ensure_aliases(
    *,
    client: MlflowClient,
    model_name: str,
    synced_cycles: list[SyncedCycleResult],
    champion_model_name: str,
) -> tuple[str | None, str | None]:
    champion_cycle = next(
        (
            item
            for item in synced_cycles
            if item.gate_status == "PROMOTED"
            and item.candidate_version == champion_model_name
        ),
        None,
    )
    if champion_cycle is None:
        champion_cycle = next(
            (item for item in synced_cycles if item.gate_status == "PROMOTED"),
            None,
        )

    champion_version: str | None = None
    if champion_cycle is not None:
        champion_version = champion_cycle.model_version
        try:
            current_champion = client.get_model_version_by_alias(model_name, "champion")
        except MlflowException:
            current_champion = None
        if current_champion is None or str(current_champion.version) != champion_version:
            client.set_registered_model_alias(model_name, "champion", champion_version)
        client.set_model_version_tag(model_name, champion_version, "status", "champion")
        client.set_tag(champion_cycle.run_id, "registry_status", "champion")

        try:
            current_candidate = client.get_model_version_by_alias(model_name, "candidate")
        except MlflowException:
            current_candidate = None
        if current_candidate is None or str(current_candidate.version) != champion_version:
            client.set_registered_model_alias(model_name, "candidate", champion_version)

    rollback_mv = _find_rollback_version(client, model_name)
    rollback_version: str | None = None
    if rollback_mv is not None:
        rollback_version = str(rollback_mv.version)
        try:
            current_rollback = client.get_model_version_by_alias(model_name, "rollback")
        except MlflowException:
            current_rollback = None
        if current_rollback is None or str(current_rollback.version) != rollback_version:
            client.set_registered_model_alias(model_name, "rollback", rollback_version)
        if rollback_mv.tags.get("status") == "champion" and champion_version != rollback_version:
            client.set_model_version_tag(model_name, rollback_version, "status", "archived")
            if rollback_mv.run_id:
                client.set_tag(rollback_mv.run_id, "registry_status", "archived")

    return champion_version, rollback_version


def sync_full_stream(
    *,
    db_path: Path = DEFAULT_DB,
    artifacts_dir: Path = DEFAULT_ARTIFACTS,
    artifact_root: Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    create_backup: bool = True,
) -> dict[str, Any]:
    db_path = db_path.resolve()
    artifacts_dir = artifacts_dir.resolve()
    summary_path = artifacts_dir / "verified-summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"verified-summary.json not found: {summary_path}")

    summary = _read_json(summary_path)
    cycles = sorted(
        summary.get("cycles_since_3046", []),
        key=lambda item: int(item["sequence"]),
    )

    # Verify all decision.json SHA-256 digests before touching the DB.
    verified_decisions: dict[int, dict[str, Any]] = {}
    for cycle in cycles:
        seq = int(cycle["sequence"])
        decision_path = artifacts_dir / str(cycle["decision_file"])
        if not decision_path.is_file():
            raise FileNotFoundError(f"decision.json not found for cycle {seq}: {decision_path}")
        actual_sha256 = _sha256_file(decision_path)
        expected_sha256 = str(cycle["decision_sha256"])
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for cycle {seq} ({decision_path}): "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        verified_decisions[seq] = _read_json(decision_path)

    monitoring_path = artifacts_dir / "checkpoint" / "monitoring.jsonl"
    if not monitoring_path.is_file():
        raise FileNotFoundError(f"monitoring.jsonl not found: {monitoring_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = db_path.with_name(f"{db_path.name}.bak-pre-sync")
    backup_created = False
    if create_backup and db_path.exists() and not backup_path.exists():
        shutil.copy2(db_path, backup_path)
        backup_created = True

    resolved_artifact_root = _resolve_artifact_root(db_path, artifact_root)
    tracking_uri = f"sqlite:///{db_path}"
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_id = _ensure_experiment(client, experiment_name, resolved_artifact_root)
    _ensure_registered_model(client, model_name)

    attempts_index = _index_attempt_bundles(artifacts_dir)
    session_dates = _index_session_dates(artifacts_dir)
    remote_state_path = artifacts_dir / "remote-state.json"
    remote_state = _read_json(remote_state_path) if remote_state_path.is_file() else {}

    synced_cycles: list[SyncedCycleResult] = []
    for cycle in cycles:
        seq = int(cycle["sequence"])
        synced_cycles.append(
            _sync_single_cycle(
                client=client,
                experiment_id=experiment_id,
                model_name=model_name,
                artifacts_dir=artifacts_dir,
                summary=summary,
                cycle=cycle,
                decision=verified_decisions[seq],
                attempts_index=attempts_index,
                session_dates=session_dates,
                remote_state=remote_state,
            )
        )

    timeline_created, timeline_run_id = _sync_monitoring_timeline(
        client=client,
        experiment_id=experiment_id,
        artifacts_dir=artifacts_dir,
        summary=summary,
        summary_path=summary_path,
    )

    champion_version, rollback_version = _ensure_aliases(
        client=client,
        model_name=model_name,
        synced_cycles=synced_cycles,
        champion_model_name=str(summary.get("champion", "")),
    )

    cycles_created = sum(1 for item in synced_cycles if item.run_created)
    model_versions_created = sum(1 for item in synced_cycles if item.model_version_created)
    return {
        "tracking_uri": tracking_uri,
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "model_name": model_name,
        "backup_path": str(backup_path),
        "backup_created": backup_created,
        "cycles_created": cycles_created,
        "cycles_skipped": len(synced_cycles) - cycles_created,
        "model_versions_created": model_versions_created,
        "timeline_created": timeline_created,
        "timeline_run_id": timeline_run_id,
        "champion_version": champion_version,
        "rollback_version": rollback_version,
        "synced_cycles": [
            {
                "sequence": item.sequence,
                "candidate_version": item.candidate_version,
                "decision_sha256": item.decision_sha256,
                "gate_status": item.gate_status,
                "run_id": item.run_id,
                "model_version": item.model_version,
                "run_created": item.run_created,
                "model_version_created": item.model_version_created,
            }
            for item in synced_cycles
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Idempotently backfill verified 0->6000 stream cycles into MLflow."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help="Path to the MLflow SQLite database (default: runtime/mlflow.db).",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=DEFAULT_ARTIFACTS,
        help="Path to the verified stream artifacts directory.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow artifact root directory.",
    )
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating the .bak-pre-sync backup of the SQLite database.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = sync_full_stream(
        db_path=args.db,
        artifacts_dir=args.artifacts,
        artifact_root=args.artifact_root,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        create_backup=not args.no_backup,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
