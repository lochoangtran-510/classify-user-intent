"""Leakage checks for development episodes retrained from the pinned backbone."""

from collections import Counter


def row_id(row):
    value = row.get("source_sample_id") or row.get("sample_id")
    if not isinstance(value, str) or not value:
        raise ValueError("Every row requires a stable sample ID")
    return value


def normalized_text(row):
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Every row requires nonempty text")
    return " ".join(text.casefold().split())


def validate_episode(episode, evaluation_rows):
    """Fail on hidden exposure, duplicate rows, or train/audit overlap (also by text)."""
    labels = episode["labels"]
    hidden = set(episode["hidden_intents"])
    if not labels or len(labels) != len(set(labels)) or hidden & set(labels) or "oos" in labels:
        raise ValueError("Invalid retained/hidden label partition")
    eval_ids = [row_id(r) for r in evaluation_rows]
    if len(eval_ids) != len(set(eval_ids)):
        raise ValueError("Duplicate evaluation IDs")
    eval_text = {normalized_text(r) for r in evaluation_rows}
    counts = {}
    for name in ("stage0", "stage1", "prototype"):
        rows = episode[name]
        ids = [row_id(r) for r in rows]
        texts = [normalized_text(r) for r in rows]
        allowed = set(labels) | ({"oos"} if name != "prototype" else set())
        if not rows or any(r["label"] not in allowed for r in rows):
            raise ValueError(f"Hidden or unregistered label in {name}")
        if len(ids) != len(set(ids)) or len(texts) != len(set(texts)):
            raise ValueError(f"Duplicate training/prototype row in {name}")
        if set(ids) & set(eval_ids) or set(texts) & eval_text:
            raise ValueError(f"Training/prototype overlaps evaluation in {name}")
        counts[name] = dict(sorted(Counter(r["label"] for r in rows).items()))
    if set(counts["prototype"]) != set(labels):
        raise ValueError("Every retained intent needs a fitted prototype")
    fitted = {(row_id(r), normalized_text(r), r["label"]) for r in episode["prototype"]}
    trained = {
        (row_id(r), normalized_text(r), r["label"])
        for name in ("stage0", "stage1")
        for r in episode[name]
    }
    if not fitted <= trained:
        raise ValueError("Prototypes must use only fine-tuning rows")
    return counts


def make_episode(name, hidden, labels, stage0, new_train, replay):
    hidden = set(hidden)
    if not hidden <= set(labels):
        raise ValueError("Unknown hidden intent")
    episode = {
        "name": name,
        "hidden_intents": sorted(hidden),
        "labels": [label for label in labels if label not in hidden],
        "stage0": [r for r in stage0 if r["label"] not in hidden],
        "stage1": [r for r in [*new_train, *replay] if r["label"] not in hidden],
        "prototype": [
            r for r in [*stage0, *new_train] if r["label"] not in hidden and r["label"] != "oos"
        ],
    }
    return episode


def expand_payload(data):
    """Materialize each episode from one shared corpus to fit remote source limits."""
    corpora = data["corpora"]
    return {
        "episodes": [
            make_episode(
                spec["name"],
                spec["hidden_intents"],
                data["labels"],
                corpora["stage0"],
                corpora["new_train"],
                corpora["replay"],
            )
            for spec in data["episodes"]
        ],
        "evaluation": data["evaluation"],
    }
