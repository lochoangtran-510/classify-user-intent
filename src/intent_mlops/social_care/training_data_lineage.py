from __future__ import annotations

import csv
import json
import tempfile
import warnings
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import DatasetInput, InputTag
from mlflow.exceptions import MlflowException

from intent_mlops.social_care.catalog import get_intent_domain

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FULL_STREAM_DIR = PROJECT_ROOT / "runtime" / "modal" / "full-stream-20260928"
DEFAULT_CLINC_DIR = PROJECT_ROOT / "data" / "processed" / "clinc_cgid_90_20_20_20_v1"

CSV_FIELDNAMES: tuple[str, ...] = (
    "sample_id",
    "label",
    "domain",
    "text",
    "original_text",
    "source",
    "reviewed_by",
    "reviewed_by_email",
    "reviewed_at",
    "pii_redacted",
    "consent_verified",
)

# Historical model version -> direct train.jsonl / session mapping for v1..v10 lineage.
HISTORICAL_DIRECT_TRAIN_PATHS: dict[str, tuple[Path, str, str]] = {
    "qwen3-v0-90": (
        DEFAULT_CLINC_DIR / "initial_train_stage0.jsonl",
        "baseline_stage0",
        "Baseline Stage-0 training set (90 initial intents + OOS)",
    ),
    "qwen3-v1-development-r0": (
        PROJECT_ROOT / "runtime" / "kaggle" / "prepared-qwen3-v1-r0" / "snapshot" / "train.jsonl",
        "training_added",
        "Stage-1 exploratory added intents (Replay R0)",
    ),
    "qwen3-v1-development": (
        PROJECT_ROOT / "runtime" / "kaggle" / "prepared-qwen3-v1-r10" / "snapshot" / "train.jsonl",
        "training_added",
        "Stage-1 exploratory added intents (Replay R10)",
    ),
    "candidate-20260913T091311-75b24ac1": (
        PROJECT_ROOT / "runtime" / "kaggle" / "prepared-qwen3-v1-cluster20-live" / "snapshot" / "train.jsonl",
        "training_added",
        "Cycle seq 1800 added intents (12 new intents)",
    ),
    "candidate-20260918T011955-1e8985b1": (
        PROJECT_ROOT / "runtime" / "kaggle" / "prepared-stage2-backlog-20260919" / "snapshot" / "train.jsonl",
        "training_added",
        "Cycle seq 2542 Stage-2 backlog added intents (17 new intents)",
    ),
    "candidate-20260921T015948-09bc12e4": (
        PROJECT_ROOT / "runtime" / "kaggle" / "prepared-s3046-20260924" / "snapshot" / "train.jsonl",
        "training_added",
        "Cycle seq 3046 added intents (5 new intents)",
    ),
}

HISTORICAL_AUTO_SESSIONS: dict[str, tuple[int, str]] = {
    "candidate-auto-807e6fe469bb45b3": (3548, "auto-807e6fe469bb45b3"),
    "candidate-auto-87ea3042f6d84482": (4295, "auto-87ea3042f6d84482"),
    "candidate-auto-00d784fc45974881": (4798, "auto-00d784fc45974881"),
    "candidate-auto-3b0d05b11361475d": (5541, "auto-3b0d05b11361475d"),
}


def normalize_training_row(row: dict[str, Any], *, default_source: str = "hitl_confirmed") -> dict[str, Any]:
    label = str(row.get("label") or row.get("confirmed_label") or row.get("resolved_label") or "").strip()
    text = str(row.get("text") or row.get("normalized_en_text") or row.get("original_text") or "").strip()
    original_text = str(row.get("original_text") or text).strip()
    sample_id = str(
        row.get("sample_id")
        or row.get("source_sample_id")
        or row.get("review_id")
        or row.get("event_id")
        or ""
    ).strip()
    domain = str(row.get("domain") or "").strip() or (
        "out_of_scope" if label == "oos" else get_intent_domain(label)
    )
    source = str(
        row.get("source")
        or row.get("review_stratum")
        or row.get("stratum")
        or default_source
    ).strip()
    reviewed_by = str(row.get("reviewed_by") or "").strip()
    reviewed_by_email = str(row.get("reviewed_by_email") or "").strip()
    reviewed_at = str(row.get("reviewed_at") or "").strip()
    return {
        "sample_id": sample_id,
        "label": label,
        "domain": domain,
        "text": text,
        "original_text": original_text,
        "source": source,
        "reviewed_by": reviewed_by,
        "reviewed_by_email": reviewed_by_email,
        "reviewed_at": reviewed_at,
        "pii_redacted": bool(row.get("pii_redacted", True)),
        "consent_verified": bool(row.get("consent_verified", True)),
    }


def summarize_reviewers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate sample counts and latest review timestamp per human reviewer."""
    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        name = str(row.get("reviewed_by") or "").strip()
        email = str(row.get("reviewed_by_email") or "").strip()
        reviewed_at = str(row.get("reviewed_at") or "").strip()
        if not name and not email:
            continue
        display_name = name or email
        key = (display_name, email)
        entry = buckets.get(key)
        if entry is None:
            entry = {
                "reviewed_by": display_name,
                "reviewed_by_email": email,
                "sample_count": 0,
                "latest_reviewed_at": reviewed_at,
                "intents": set(),
            }
            buckets[key] = entry
        entry["sample_count"] += 1
        lbl = str(row.get("label") or row.get("confirmed_label") or "").strip()
        if lbl:
            entry["intents"].add(lbl)
        if reviewed_at and (not entry["latest_reviewed_at"] or reviewed_at > entry["latest_reviewed_at"]):
            entry["latest_reviewed_at"] = reviewed_at

    summary = [
        {
            "reviewed_by": item["reviewed_by"],
            "reviewed_by_email": item["reviewed_by_email"],
            "sample_count": int(item["sample_count"]),
            "latest_reviewed_at": item["latest_reviewed_at"],
            "intents": sorted(item["intents"]),
        }
        for item in buckets.values()
    ]
    summary.sort(key=lambda r: (-int(r["sample_count"]), r["reviewed_by"]))
    return summary


def format_reviewers_tag(reviewers: list[dict[str, Any]], *, max_len: int = 240) -> str:
    """Format a compact human-readable reviewer summary for MLflow tags & notifications."""
    if not reviewers:
        return ""
    parts: list[str] = []
    for item in reviewers:
        name = str(item.get("reviewed_by") or "").strip()
        email = str(item.get("reviewed_by_email") or "").strip()
        cnt = int(item.get("sample_count", 0))
        if email:
            parts.append(f"{name} ({email}): {cnt}")
        else:
            parts.append(f"{name}: {cnt}")
    joined = "; ".join(parts)
    if len(joined) <= max_len:
        return joined
    return joined[: max_len - 3].rstrip() + "..."


def read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_historical_training_rows(
    source_model_version: str,
    *,
    artifacts_dir: Path = DEFAULT_FULL_STREAM_DIR,
    clinc_dir: Path = DEFAULT_CLINC_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve exact added/baseline training utterances for historical MLflow versions v1..v10."""
    if source_model_version in HISTORICAL_DIRECT_TRAIN_PATHS:
        path, context, note = HISTORICAL_DIRECT_TRAIN_PATHS[source_model_version]
        if source_model_version == "qwen3-v0-90":
            path = clinc_dir / "initial_train_stage0.jsonl"
        raw_rows = read_jsonl_rows(path)
        rows = [normalize_training_row(r, default_source=context) for r in raw_rows if r.get("text")]
        counts = dict(sorted(Counter(r["label"] for r in rows if r["label"]).items()))
        new_intents = sorted(lbl for lbl in counts if lbl != "oos")
        return rows, {
            "context": context,
            "note": note,
            "new_intents": new_intents,
            "intent_counts": counts,
            "added_sample_count": len(rows),
            "source_file": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
        }

    if source_model_version in HISTORICAL_AUTO_SESSIONS:
        sequence, session_name = HISTORICAL_AUTO_SESSIONS[source_model_version]
        manifest_path = (
            artifacts_dir / "remote" / "sessions" / session_name / "snapshot" / "promotion_data_manifest.json"
        )
        resolved_path = artifacts_dir / "checkpoint" / "resolved-reviews.jsonl"
        stream_path = clinc_dir / "stream.jsonl"
        if manifest_path.is_file() and resolved_path.is_file() and stream_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            new_intents = sorted(str(x) for x in manifest.get("new_intents", []))
            new_set = set(new_intents)
            stream_lookup: dict[str, str] = {}
            with stream_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    eid = str(item.get("event_id") or item.get("sample_id") or "")
                    if eid:
                        stream_lookup[eid] = str(item.get("text", "")).strip()

            rows: list[dict[str, Any]] = []
            with resolved_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    rev = json.loads(line)
                    if (
                        rev.get("result") == "NEW_INTENT"
                        and str(rev.get("resolved_label", "")) in new_set
                        and int(rev.get("released_at_sequence", 0)) <= sequence
                    ):
                        sid = str(rev.get("sample_id", ""))
                        txt = stream_lookup.get(sid, "")
                        if txt:
                            rows.append(
                                normalize_training_row(
                                    {
                                        "sample_id": sid,
                                        "label": str(rev["resolved_label"]),
                                        "text": txt,
                                        "original_text": txt,
                                        "source": f"{rev.get('stratum', 'DISCOVERY')} ({rev.get('review_window_id', '')})",
                                    }
                                )
                            )
            rows.sort(key=lambda r: (r["label"], r["sample_id"]))
            counts = dict(sorted(Counter(r["label"] for r in rows).items()))
            return rows, {
                "context": "training_added",
                "note": f"Cycle seq {sequence} added intents ({len(new_intents)} new intents, {len(rows)} confirmed utterances)",
                "new_intents": new_intents,
                "intent_counts": counts,
                "added_sample_count": len(rows),
                "replay_sample_count": int(manifest.get("replay_sample_count", 0)),
                "snapshot_sha256": str(manifest.get("artifact_sha256", {}).get("train.jsonl", "")),
                "source_file": f"resolved-reviews.jsonl (<= seq {sequence})",
            }

    return [], {
        "context": "training_added",
        "note": "",
        "new_intents": [],
        "intent_counts": {},
        "added_sample_count": 0,
    }


def write_training_data_files(
    target_dir: Path,
    *,
    rows: list[dict[str, Any]],
    dataset_name: str,
    model_version_name: str,
    new_intents: list[str],
    replay_sample_count: int = 0,
    total_intent_count: int = 0,
    snapshot_sha256: str = "",
    context: str = "training_added",
    note: str = "",
) -> dict[str, Path]:
    """Write added_training_data.csv, added_training_data.jsonl, and added_data_summary.json."""
    target_dir.mkdir(parents=True, exist_ok=True)
    normalized = [normalize_training_row(r) for r in rows]
    intent_counts = dict(sorted(Counter(r["label"] for r in normalized if r["label"]).items()))
    resolved_intents = sorted(set(new_intents) | {k for k in intent_counts if k != "oos"})

    csv_path = target_dir / "added_training_data.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        for item in normalized:
            writer.writerow({k: item.get(k, "") for k in CSV_FIELDNAMES})

    jsonl_path = target_dir / "added_training_data.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in normalized),
        encoding="utf-8",
    )

    reviewers = summarize_reviewers(normalized)
    summary_payload = {
        "dataset_name": dataset_name,
        "model_version_name": model_version_name,
        "context": context,
        "note": note,
        "new_intents": resolved_intents,
        "intent_counts": intent_counts,
        "added_sample_count": len(normalized),
        "replay_sample_count": int(replay_sample_count),
        "total_intent_count": int(total_intent_count),
        "snapshot_sha256": snapshot_sha256,
        "reviewers": reviewers,
        "artifact_csv": "training_data/added_training_data.csv",
        "artifact_jsonl": "training_data/added_training_data.jsonl",
    }
    summary_path = target_dir / "added_data_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "csv": csv_path,
        "jsonl": jsonl_path,
        "summary": summary_path,
    }


def log_added_training_data_to_mlflow(
    client: MlflowClient,
    run_id: str,
    *,
    dataset_name: str,
    model_version_name: str,
    rows: list[dict[str, Any]],
    new_intents: list[str],
    replay_sample_count: int = 0,
    total_intent_count: int = 0,
    snapshot_sha256: str = "",
    context: str = "training_added",
    note: str = "",
) -> dict[str, str]:
    """Upload added training CSV/JSONL/summary artifacts + MLflow Dataset Input + lineage tags."""
    normalized = [normalize_training_row(r) for r in rows]
    intent_counts = dict(sorted(Counter(r["label"] for r in normalized if r["label"]).items()))
    resolved_intents = sorted(set(new_intents) | {k for k in intent_counts if k != "oos"})

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        out_dir = Path(tmp_dir_str) / "training_data"
        files = write_training_data_files(
            out_dir,
            rows=normalized,
            dataset_name=dataset_name,
            model_version_name=model_version_name,
            new_intents=resolved_intents,
            replay_sample_count=replay_sample_count,
            total_intent_count=total_intent_count,
            snapshot_sha256=snapshot_sha256,
            context=context,
            note=note,
        )
        for path in files.values():
            client.log_artifact(run_id, str(path), artifact_path="training_data")

    # Log native MLflow Dataset Input so "Datasets" shows up directly on Run & Experiments view.
    try:
        import mlflow.data

        df = pd.DataFrame(
            normalized or [{k: "" for k in CSV_FIELDNAMES}],
            columns=list(CSV_FIELDNAMES),
        )
        # Ensure clean string/bool dtypes for MLflow schema inference
        for col in (
            "sample_id",
            "label",
            "domain",
            "text",
            "original_text",
            "source",
            "reviewed_by",
            "reviewed_by_email",
            "reviewed_at",
        ):
            df[col] = df[col].astype(str)
        df["pii_redacted"] = df["pii_redacted"].astype(bool)
        df["consent_verified"] = df["consent_verified"].astype(bool)

        run_info = client.get_run(run_id).info
        art_source = f"{run_info.artifact_uri.rstrip('/')}/training_data/added_training_data.csv"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ds = mlflow.data.from_pandas(df, source=art_source, name=dataset_name)
        client.log_inputs(
            run_id=run_id,
            datasets=[
                DatasetInput(
                    dataset=ds._to_mlflow_entity(),
                    tags=[InputTag(key="mlflow.data.context", value=context)],
                )
            ],
        )
    except (MlflowException, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        # Never break run completion if MLflow server/version rejects DatasetInput
        warnings.warn(f"Skipping MLflow DatasetInput logging: {exc}", stacklevel=2)

    reviewers = summarize_reviewers(normalized)
    reviewers_tag = format_reviewers_tag(reviewers)
    lineage_tags = {
        "added_dataset_name": dataset_name,
        "added_intents": ",".join(resolved_intents[:25]) + ("..." if len(resolved_intents) > 25 else ""),
        "added_intent_count": str(len(resolved_intents)),
        "added_sample_count": str(len(normalized)),
        "training_data_artifact": "training_data/added_training_data.csv",
        "training_data_context": context,
        "reviewer_count": str(len(reviewers)),
        **({"reviewers": reviewers_tag} if reviewers_tag else {}),
    }
    for key, val in lineage_tags.items():
        try:
            client.set_tag(run_id, key, val)
        except MlflowException:
            pass
    return lineage_tags


def _artifact_uri_to_local_dir(artifact_uri: str | None) -> Path | None:
    if not artifact_uri:
        return None
    if artifact_uri.startswith("file://"):
        parsed = urlparse(artifact_uri)
        p = Path(unquote(parsed.path))
        return p if p.exists() else None
    p = Path(artifact_uri)
    return p if p.exists() else None


def read_training_data_from_mlflow_run(
    client: MlflowClient | None,
    *,
    run_id: str | None,
    artifact_uri: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read added training utterances from MLflow run artifacts (local URI or remote download)."""
    summary: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    local_root = _artifact_uri_to_local_dir(artifact_uri)
    if local_root is not None:
        summary_file = local_root / "training_data" / "added_data_summary.json"
        if summary_file.is_file():
            try:
                summary = json.loads(summary_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                summary = {}
        for rel in (
            "training_data/added_training_data.jsonl",
            "snapshot/train.jsonl",
        ):
            cand = local_root / rel
            if cand.is_file():
                rows = [normalize_training_row(r) for r in read_jsonl_rows(cand)]
                if rows:
                    return rows, summary

    if client is not None and run_id:
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                dl_sum = client.download_artifacts(
                    run_id, "training_data/added_data_summary.json", tmp_dir
                )
                if Path(dl_sum).is_file():
                    summary = json.loads(Path(dl_sum).read_text(encoding="utf-8"))
            except (MlflowException, OSError, json.JSONDecodeError):
                pass
            for rel in (
                "training_data/added_training_data.jsonl",
                "snapshot/train.jsonl",
            ):
                try:
                    dl_path = client.download_artifacts(run_id, rel, tmp_dir)
                    if Path(dl_path).is_file():
                        rows = [normalize_training_row(r) for r in read_jsonl_rows(Path(dl_path))]
                        if rows:
                            return rows, summary
                except (MlflowException, OSError, json.JSONDecodeError):
                    continue

    return rows, summary
