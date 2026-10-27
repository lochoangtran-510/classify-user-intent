"""Frozen definitions for the paired V1 masked-CE / supervised-contrastive experiment.

Torch is imported inside numerical functions so preparing the locked GPU payload
does not require a local CUDA or Torch installation. This source is also inlined
into the standalone worker; keep its imports independent of this package.
"""

import math
import random
from collections import Counter


def paired_epoch_order(labels, seed, epoch):
    """Return every row once, with same-class pairs preceding leftover singletons.

    With an even microbatch size, a complete pair never crosses a microbatch
    boundary. OOS can be paired for sampling but is excluded from SupCon.
    Both experimental arms must use the identical order and epoch seed.
    """
    if not isinstance(seed, int) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Sampler seed and nonnegative epoch must be integers")
    grouped = {}
    for index, label in enumerate(labels):
        grouped.setdefault(label, []).append(index)
    generator = random.Random(seed + epoch)
    pairs, singles = [], []
    for indices in grouped.values():
        generator.shuffle(indices)
        pair_count = len(indices) // 2
        pairs.extend(indices[2 * i : 2 * i + 2] for i in range(pair_count))
        if len(indices) % 2:
            singles.append(indices[-1])
    generator.shuffle(pairs)
    generator.shuffle(singles)
    return [index for pair in pairs for index in pair] + singles


def masked_completion_ce(logits, labels):
    """Causal-LM cross-entropy averaged over non-masked completion target tokens.

    The caller supplies -100 for prompt and padding targets, matching Hugging
    Face's usual completion-only causal loss. A masked prompt's final logit still
    predicts the first completion token after shifting.
    """
    import torch
    from torch.nn import functional

    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("Expected logits [batch,tokens,vocab] and labels [batch,tokens]")
    shifted_labels = labels[:, 1:].contiguous()
    count = shifted_labels.ne(-100).sum()
    if not bool(count):
        return logits.float().sum() * 0.0
    loss_sum = functional.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return loss_sum / count.to(dtype=torch.float32)


def detector_last_prompt(hidden, attention_mask):
    """Unit-normalize the last attended token of a prompt-only detector input.

    This requires the detector's own prompt-only forward pass, without assistant
    answer tokens. It supports both padding sides; a token-count-minus-one index
    is insufficient for left padding. No hidden states are detached.
    """
    import torch
    from torch.nn import functional

    if hidden.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("Expected hidden [batch,tokens,dimension] and attention mask")
    if hidden.shape[:2] != attention_mask.shape:
        raise ValueError("Hidden state and attention mask shape mismatch")
    mask = attention_mask.bool()
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Every detector prompt must have at least one attended token")
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    indices = positions.masked_fill(~mask, -1).max(dim=1).values
    selected = hidden[torch.arange(hidden.shape[0], device=hidden.device), indices].float()
    return functional.normalize(selected, p=2, dim=-1)


def supervised_contrastive_loss(views, class_ids, temperature=0.1, row_ids=None):
    """Return SupCon and diagnostics using only known-class prompt views.

    ``views`` has shape [rows,views,dimensions]. All views of rows sharing a
    nonnegative class ID are positives except the anchor itself. Class ID -1 is
    OOS and is excluded from both anchors and denominator, avoiding a fictitious
    common OOS class. Mean positive log probabilities are averaged over anchors
    with at least one positive. Multiple views include same-row dropout positives;
    statistics separately record support from distinct rows of the same class.
    """
    import torch
    from torch.nn import functional

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Contrastive temperature must be finite and positive")
    if views.ndim != 3 or views.shape[1] < 1 or views.shape[2] < 1:
        raise ValueError("Expected embeddings [rows,views,dimensions]")
    if class_ids.ndim != 1 or class_ids.shape[0] != views.shape[0]:
        raise ValueError("Class ID and embedding row alignment mismatch")
    if class_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Class IDs must be integer tensors")
    if bool(class_ids.lt(-1).any()):
        raise ValueError("Class IDs must be known nonnegative IDs or OOS -1")
    if class_ids.device != views.device:
        raise ValueError("Class IDs and views must use the same device")
    if row_ids is not None and len(row_ids) != views.shape[0]:
        raise ValueError("Source row ID and embedding alignment mismatch")

    original_labels = class_ids.detach().cpu().tolist()
    original_rows = list(range(len(original_labels))) if row_ids is None else list(row_ids)
    known_rows = [i for i, label in enumerate(original_labels) if label >= 0]
    classes = Counter(original_labels[i] for i in known_rows)
    distinct_rows = {}
    for index in known_rows:
        distinct_rows.setdefault(original_labels[index], set()).add(original_rows[index])
    view_count = views.shape[1]
    stats = {
        "rows": len(original_labels),
        "known_rows": len(known_rows),
        "oos_rows_excluded": len(original_labels) - len(known_rows),
        "views_per_row": view_count,
        "known_classes": len(classes),
        "known_anchors": len(known_rows) * view_count,
        "anchors_with_negative": len(known_rows) * view_count if len(classes) > 1 else 0,
        "microbatches_without_negatives": int(len(classes) < 2),
        "anchors_with_positive": sum(
            classes[original_labels[i]] * view_count > 1 for i in known_rows
        )
        * view_count,
        "anchors_with_distinct_row_positive": sum(
            len(distinct_rows[original_labels[i]]) > 1 for i in known_rows
        )
        * view_count,
    }
    known = class_ids.ge(0)
    embeddings = functional.normalize(views[known].float(), p=2, dim=-1)
    embeddings = embeddings.reshape(-1, views.shape[2])
    if embeddings.shape[0] < 2 or stats["anchors_with_positive"] == 0:
        return views.float().sum() * 0.0, stats
    labels = class_ids[known].repeat_interleave(view_count)
    identity = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = labels[:, None].eq(labels[None, :]) & ~identity
    similarities = embeddings @ embeddings.T / temperature
    similarities = similarities.masked_fill(identity, -torch.inf)
    log_probability = similarities - torch.logsumexp(similarities, dim=1, keepdim=True)
    positive_log_probability = torch.where(positives, log_probability, 0.0).sum(dim=1)
    positive_count = positives.sum(dim=1)
    eligible = positive_count.gt(0)
    loss = -(positive_log_probability[eligible] / positive_count[eligible]).mean()
    return loss, stats
