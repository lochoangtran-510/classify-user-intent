from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from intent_mlops.retraining.evidence import (
    RetrainProtocolError,
    ReviewRecord,
    ReviewResult,
    canonical_sha256,
)
from intent_mlops.retraining.policy import RetrainAction, RetrainDecision

PUBLIC_STREAM_FORBIDDEN_FIELDS = frozenset(
    {
        "label",
        "true_label",
        "intent",
        "stage",
        "stage_id",
        "phase",
        "benchmark_stage",
        "benchmark_phase",
        "future_intent_count",
        "hidden_ground_truth",
    }
)


@dataclass(frozen=True)
class ConfirmedTrainingRows:
    rows: tuple[dict[str, Any], ...]
    manifest: dict[str, Any]


def materialize_confirmed_training_rows(
    *,
    public_events: Iterable[dict[str, Any]],
    review_rows: Iterable[dict[str, Any]],
    retrain_decision: RetrainDecision,
    verified_historical_reviews: Iterable[ReviewRecord] = (),
) -> ConfirmedTrainingRows:
    """Join reviewed labels to public text without consulting benchmark ground truth.

    NEW_INTENT reviews that are not selected by the retrain decision stay in the
    accumulator for a later candidate. Existing-intent and true-OOS reviews are
    never turned into new-intent training rows.
    """
    if retrain_decision.action != RetrainAction.RETRAIN_REQUEST:
        raise RetrainProtocolError("confirmed training rows require a RETRAIN_REQUEST")
    selected_raw = retrain_decision.output.get("selected_new_intents")
    if not isinstance(selected_raw, list) or not selected_raw:
        raise RetrainProtocolError("retrain decision has no selected_new_intents")
    selected = tuple(str(label).strip() for label in selected_raw)
    if any(not label for label in selected) or len(selected) != len(set(selected)):
        raise RetrainProtocolError("selected_new_intents must be unique non-empty labels")
    selected_set = set(selected)

    event_by_id: dict[str, dict[str, str]] = {}
    for index, raw in enumerate(public_events):
        leaked = sorted(PUBLIC_STREAM_FORBIDDEN_FIELDS & set(raw))
        if leaked:
            raise RetrainProtocolError(
                f"public event {index} leaks labels or task boundaries: " + ", ".join(leaked)
            )
        sample_id = _sample_id(raw)
        text = str(raw.get("text", "")).strip()
        if not sample_id or not text:
            raise RetrainProtocolError(f"public event {index} requires event_id and text")
        if sample_id in event_by_id:
            raise RetrainProtocolError(f"public stream contains duplicate event_id {sample_id}")
        event_by_id[sample_id] = {
            "sample_id": sample_id,
            "text": text,
            "timestamp": str(raw.get("timestamp", "")),
        }

    reviews = tuple(ReviewRecord.from_dict(dict(row)) for row in review_rows)
    review_ids = [review.sample_id for review in reviews]
    if len(review_ids) != len(set(review_ids)):
        raise RetrainProtocolError("review data contains duplicate sample IDs")
    historical = {record.sample_id: record for record in verified_historical_reviews}
    wrong_model = [
        review.sample_id
        for review in reviews
        if review.source_model_version != retrain_decision.champion_version
        and historical.get(review.sample_id) != review
    ]
    if wrong_model:
        raise RetrainProtocolError(
            "review data mixes champion versions: " + ", ".join(wrong_model[:3])
        )

    rows: list[dict[str, Any]] = []
    ignored_confirmed_labels: Counter[str] = Counter()
    for review in reviews:
        if review.result != ReviewResult.NEW_INTENT:
            continue
        label = str(review.resolved_label)
        if label not in selected_set:
            ignored_confirmed_labels[label] += 1
            continue
        event = event_by_id.get(review.sample_id)
        if event is None:
            raise RetrainProtocolError(
                f"reviewed sample {review.sample_id} is missing from the public stream"
            )
        rows.append(
            {
                **event,
                "label": label,
                "confirmed_by_review": True,
                "review_stratum": review.stratum,
                "review_inclusion_probability": review.inclusion_probability,
                "source_model_version": review.source_model_version,
                "source_retrain_decision_sha256": retrain_decision.decision_sha256,
            }
        )

    counts = Counter(str(row["label"]) for row in rows)
    missing = sorted(selected_set - set(counts))
    if missing:
        raise RetrainProtocolError(
            "selected intents have no materialized reviewed samples: " + ", ".join(missing)
        )
    rows.sort(key=lambda row: (str(row["label"]), str(row["sample_id"])))
    manifest = {
        "manifest_version": "1.0",
        "source": "human_or_oracle_review_only",
        "champion_version": retrain_decision.champion_version,
        "dataset_version": retrain_decision.dataset_version,
        "retrain_decision_id": retrain_decision.decision_id,
        "retrain_decision_sha256": retrain_decision.decision_sha256,
        "selected_new_intents": list(selected),
        "selected_sample_counts": dict(sorted(counts.items())),
        "ignored_confirmed_intent_counts": dict(sorted(ignored_confirmed_labels.items())),
        "row_count": len(rows),
        "rows_sha256": canonical_sha256(rows),
        "benchmark_ground_truth_used": False,
    }
    return ConfirmedTrainingRows(rows=tuple(rows), manifest=manifest)


def _sample_id(row: dict[str, Any]) -> str:
    for name in ("event_id", "sample_id", "id"):
        if row.get(name) is not None and str(row[name]).strip():
            return str(row[name]).strip()
    return ""
