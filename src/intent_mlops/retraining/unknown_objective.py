"""Subset-conditioned unknown supervision, shared by CPU preflight and GPU worker.

Only retained-known training labels are accepted. Torch is imported lazily so
the deterministic data plan and tokenizer checks also run without a GPU.
"""

import hashlib
import json
import random
from collections import Counter

UNKNOWN_ARMS = ["candidate_ce", "candidate_unknown"]
CANDIDATE_SYSTEM = (
    "You are an intent classification model. Select exactly one of the candidate intent labels "
    "that matches the user utterance. If none of the candidate intents applies, return oos. "
    "Output only the canonical label or oos, without explanation or punctuation."
)


def stable_hash(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def candidate_messages(text, candidates):
    if not candidates or len(candidates) != len(set(candidates)) or "oos" in candidates:
        raise ValueError("Candidates must be distinct retained known labels")
    return [
        {"role": "system", "content": CANDIDATE_SYSTEM},
        {
            "role": "user",
            "content": "Candidate intents: "
            + ", ".join(candidates)
            + "\nUser utterance:\n"
            + text.strip(),
        },
    ]


def epoch_views(rows, labels, arm, seed, epoch):
    """One view per row per epoch, with a rotating four-phase schedule per class.

    Phases 0/1 use the full known set. Phases 2/3 use half of it. Control
    subsets always contain the gold intent. Treatment phase 3 replaces that
    intent with a distractor and targets oos. Every known row has at least one
    full-set, correct-label exposure within any three consecutive epochs.
    """
    if arm not in UNKNOWN_ARMS or type(epoch) is not int or epoch < 0:
        raise ValueError("Invalid arm or epoch")
    if len(labels) < 4 or len(labels) != len(set(labels)) or "oos" in labels:
        raise ValueError("Require at least four distinct known labels")
    ids = [r["source_sample_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate training ID")
    groups = {}
    for i, row in enumerate(rows):
        if row["label"] not in [*labels, "oos"]:
            raise ValueError("Hidden or unregistered training label")
        groups.setdefault(row["label"], []).append(i)
    ranks = {}
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: stable_hash([seed, ids[i], "phase"]))
        ranks.update({index: rank for rank, index in enumerate(ordered)})
    views = []
    size = len(labels) // 2
    for i, row in enumerate(rows):
        gold = row["label"]
        phase = (ranks[i] + epoch) % 4
        generator = random.Random(int(stable_hash([seed, ids[i], epoch, "candidates"]), 16))
        candidates = list(labels)
        generator.shuffle(candidates)
        target = gold
        kind = "full"
        if phase >= 2:
            if gold == "oos":
                candidates = candidates[:size]
                kind = "subset_oos"
            else:
                others = [label for label in candidates if label != gold]
                candidates = others[: size - 1]
                position = generator.randrange(size)
                candidates.insert(position, gold)
                kind = "subset_present"
                if arm == "candidate_unknown" and phase == 3:
                    candidates[position] = others[size - 1]
                    target, kind = "oos", "subset_excluded"
        views.append(
            {"source_sample_id": ids[i], "candidates": candidates, "target": target, "kind": kind}
        )
    return views


def encode_completion(tokenizer, prompt_messages, target, maximum):
    start = tokenizer.apply_chat_template(
        prompt_messages, tokenize=True, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        [*prompt_messages, {"role": "assistant", "content": target}],
        tokenize=True,
        add_generation_prompt=False,
    )
    if full[: len(start)] != start:
        raise ValueError("Chat template completion prefix mismatch")
    suffix = full[len(start) :]
    if tokenizer.eos_token_id not in suffix:
        raise ValueError("Missing completion EOS")
    suffix = suffix[: suffix.index(tokenizer.eos_token_id) + 1]
    if len(suffix) < 2 or len(start) + len(suffix) > maximum:
        raise ValueError("Empty label or completion would be truncated")
    return start + suffix, len(start), suffix


def encode_training_epoch(rows, labels, arm, seed, epoch, tokenizer, maximum):
    views = epoch_views(rows, labels, arm, seed, epoch)
    encoded, audit = [], Counter()
    for row, view in zip(rows, views, strict=True):
        full, start, _ = encode_completion(
            tokenizer,
            candidate_messages(row["text"], view["candidates"]),
            view["target"],
            maximum,
        )
        encoded.append({"full": full, "start": start, "row_id": view["source_sample_id"]})
        audit["rows"] += 1
        audit["input_tokens"] += len(full)
        audit["prompt_tokens"] += start
        audit["completion_tokens"] += len(full) - start
        audit[view["kind"]] += 1
        audit["unknown_targets"] += int(view["target"] == "oos")
        audit["historical_oos_rows"] += int(row["label"] == "oos")
    return encoded, {
        "view_sha256": stable_hash(views),
        "encoded_sha256": stable_hash(encoded),
        "counts": dict(audit),
        "max_input_tokens": max(len(r["full"]) for r in encoded),
        "excluded_by_label": dict(
            sorted(
                Counter(
                    row["label"]
                    for row, view in zip(rows, views, strict=True)
                    if view["kind"] == "subset_excluded"
                ).items()
            )
        ),
    }


def completion_log_probabilities(logits, labels):
    """Per-row mean log P of canonical label plus EOS, using raw vocabulary logits.

    Prompt/padding targets are -100. A causal shift is applied before selecting
    completion positions. Training minimizes the negative row mean, giving
    each utterance equal weight even when oos has fewer tokens than a label.
    """
    import torch
    from torch.nn import functional as F

    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("Mismatched logits/targets")
    shifted = labels[:, 1:]
    mask = shifted.ne(-100)
    counts = mask.sum(dim=1)
    if not bool(counts.gt(0).all()):
        raise ValueError("Every row requires unmasked completion tokens")
    # Selecting before casting avoids a float32 copy of all long-prompt logits.
    values = -F.cross_entropy(logits[:, :-1][mask].float(), shifted[mask], reduction="none")
    row_indices = torch.arange(len(labels), device=labels.device)[:, None].expand_as(shifted)[mask]
    totals = torch.zeros(len(labels), device=logits.device, dtype=values.dtype)
    totals = totals.scatter_add(0, row_indices, values)
    return totals / counts
