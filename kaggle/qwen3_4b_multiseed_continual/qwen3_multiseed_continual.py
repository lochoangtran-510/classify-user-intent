"""Self-contained Kaggle GPU autonomous 6,000-request continual QLoRA runner.

Executes the exact task-free continual open-world intent protocol (stream
serving, 20% K-means+audit review, 50-request delayed oracle, R10 warm-start
QLoRA retraining, prototype cosine OOD calibration, and paired G1-G5 promotion
gating) for any CLINC150 90/20/20/20 seed without external Modal HTTP calls.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import json
import math
import os

# Keep all attached GPUs visible so isolated training workers can launch 2-GPU DDP
# via `accelerate launch`, while parent inference/evaluation stays pinned to cuda:0.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import random
import shutil
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from statistics import NormalDist
from typing import Any

CONFIG = json.loads(r'''__INTENT_MLOPS_MULTISEED_CONFIG_JSON__''')
WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
TEMP_DIR = Path(os.environ.get("KAGGLE_TEMP_DIR", "/kaggle/temp"))
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
OUT_DIR = WORKING_DIR / "multiseed_continual_output"
ADAPTERS_DIR = TEMP_DIR / "adapters"
CHECKPOINT_ROOT = TEMP_DIR / "continual_checkpoints"

EVAL_SYSTEM_PROMPT = (
    "You are an intent classification model. "
    "Given one user utterance, predict its canonical intent label. "
    "Return exactly one label. "
    "If the utterance is out of scope, return oos. "
    "Output only the label without explanation, JSON, prefix, "
    "punctuation, or additional text."
)
TRAIN_SYSTEM_PROMPT = (
    "You are an intent classification model. Given one user utterance, predict its "
    "canonical intent label. Return exactly one label. If the utterance is out of "
    "scope, return oos. Output only the label without explanation or punctuation."
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _stable_order(values: list[str], salt: str) -> list[str]:
    return sorted(values, key=lambda v: hashlib.sha256(f"{salt}:{v}".encode()).hexdigest())


def _budget_threshold(scores: list[float], alpha: float = 0.03) -> float:
    import numpy as np

    arr = np.sort(np.asarray(scores, dtype=float))
    if len(arr) == 0 or not np.isfinite(arr).all() or not 0 < alpha < 1:
        raise ValueError("Require finite calibration scores and 0 < alpha < 1")
    rank = math.ceil((len(arr) + 1) * (1.0 - alpha))
    if rank > len(arr):
        raise ValueError("Insufficient calibration samples for budget_threshold")
    return float(np.nextafter(arr[rank - 1], np.inf))


def _wilson_interval(successes: float, total: float, confidence: float) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = max(0.0, min(1.0, successes / total))
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    spread = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, center - spread), min(1.0, center + spread)


def _wilson_upper_one_sided(successes: int, total: int, confidence: float) -> float:
    if total <= 0:
        raise ValueError("No negative samples for known-FPR")
    z = NormalDist().inv_cdf(confidence)
    p = successes / total
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    spread = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    return min(1.0, (center + spread) / denom)


def _install_dependencies() -> None:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "transformers==4.57.1",
            "peft==0.18.1",
            "accelerate==1.10.1",
            "bitsandbytes==0.48.2",
            "fastembed==0.7.4",
            "scikit-learn",
            "pandas",
            "pyarrow",
        ]
    )


def _find_v0_bundle() -> Path:
    expected = CONFIG["parent_artifact"]
    matches: list[Path] = []
    for manifest_path in INPUT_ROOT.rglob("training_manifest.json"):
        try:
            manifest = _load_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            continue
        bundle = manifest_path.parent
        adapter_dir = bundle / "adapter"
        if not (adapter_dir / "adapter_model.safetensors").is_file():
            continue
        if manifest.get("model_version") != expected["model_version"]:
            continue
        if manifest.get("stage0_train_sha256") != expected["stage0_train_sha256"]:
            continue
        if expected.get("adapter_model_sha256"):
            if _sha256_file(adapter_dir / "adapter_model.safetensors") != expected["adapter_model_sha256"]:
                continue
        matches.append(bundle)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected 1 verified V0 bundle matching {expected['model_version']}, found {len(matches)}"
        )
    return matches[0]


def _unpack_data() -> dict[str, Any]:
    raw = json.loads(zlib.decompress(base64.b64decode(CONFIG["data_zlib_base64"])).decode("utf-8"))
    for name, expected_hash in CONFIG["data_sha256"].items():
        if hashlib.sha256(raw[name].encode("utf-8")).hexdigest() != expected_hash:
            raise RuntimeError(f"Embedded dataset hash mismatch: {name}")
    return {
        "initial_train": [json.loads(l) for l in raw["initial_train_stage0.jsonl"].splitlines() if l.strip()],
        "stream": [json.loads(l) for l in raw["stream.jsonl"].splitlines() if l.strip()],
        "oracle": [json.loads(l) for l in raw["oracle.jsonl"].splitlines() if l.strip()],
        "validation_pool": [json.loads(l) for l in raw["validation_pool.jsonl"].splitlines() if l.strip()],
        "test_pool": [json.loads(l) for l in raw["test_pool.jsonl"].splitlines() if l.strip()],
        "label_registry": json.loads(raw["label_registry.json"]),
    }


def _messages(text: str, system_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Classify the intent of the following utterance:\n{text.strip()}"},
    ]


def _build_prefix_trie(sequences: list[tuple[int, ...]], eos_token_id: int) -> dict[tuple[int, ...], list[int]]:
    buckets: dict[tuple[int, ...], set[int]] = defaultdict(set)
    for seq in sequences:
        for i in range(len(seq)):
            buckets[seq[:i]].add(seq[i])
    trie = {prefix: sorted(tokens) for prefix, tokens in buckets.items()}
    trie[("__eos__",)] = [eos_token_id]
    return trie


def _label_sequences(tokenizer: Any, labels: list[str], system_prompt: str) -> dict[str, tuple[int, ...]]:
    dummy = _messages("x", system_prompt)
    dummy_prompt = tokenizer.apply_chat_template(dummy, tokenize=True, add_generation_prompt=True)
    result: dict[str, tuple[int, ...]] = {}
    eos = tokenizer.eos_token_id
    for label in labels:
        full = tokenizer.apply_chat_template(
            [*dummy, {"role": "assistant", "content": label}],
            tokenize=True,
            add_generation_prompt=False,
        )
        if full[: len(dummy_prompt)] != dummy_prompt:
            raise RuntimeError(f"Chat template prefix mismatch for {label}")
        suffix = full[len(dummy_prompt) :]
        suffix = suffix[: suffix.index(eos) + 1] if eos in suffix else [*suffix, eos]
        result[label] = tuple(suffix)
    return result


def _load_eval_model(base_model_id: str, revision: str, adapter_dir: Path, device: Any):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        revision=revision,
        quantization_config=quant,
        device_map={"": 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
    model.eval()
    model.config.use_cache = True
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def _release_gpu(tag: str = "", device_idx: int = 0) -> None:
    import torch

    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device_idx)
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        if tag:
            alloc = torch.cuda.memory_allocated(device_idx) / 1024**3
            resv = torch.cuda.memory_reserved(device_idx) / 1024**3
            print(f"[VRAM:{tag}] allocated={alloc:.2f}GB reserved={resv:.2f}GB", flush=True)


def _extract_prototypes(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    known_intents: list[str],
    device: Any,
    batch_size: int = 16,
    max_length: int = 256,
):
    import torch
    import torch.nn.functional as F

    label_to_idx = {lbl: i for i, lbl in enumerate(known_intents)}
    hidden_size = int(model.config.hidden_size)
    sums = torch.zeros(len(known_intents), hidden_size, dtype=torch.float32, device=device)
    counts = torch.zeros(len(known_intents), dtype=torch.int64, device=device)
    known_rows = [r for r in rows if r["label"] in label_to_idx]
    for offset in range(0, len(known_rows), batch_size):
        batch = known_rows[offset : offset + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                _messages(r["text"], EVAL_SYSTEM_PROMPT),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        ).to(device)
        with torch.inference_mode():
            try:
                out = model(
                    **encoded,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                    logits_to_keep=1,
                )
            except TypeError:
                out = model(
                    **encoded,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
            emb = F.normalize(out.hidden_states[-1][:, -1, :].float(), dim=-1)
        idx = torch.tensor([label_to_idx[r["label"]] for r in batch], dtype=torch.long, device=device)
        sums.index_add_(0, idx, emb)
        counts.index_add_(0, idx, torch.ones_like(idx))
    if (counts <= 0).any():
        missing = [known_intents[i] for i, c in enumerate(counts.tolist()) if c <= 0]
        raise RuntimeError(f"Missing prototype rows for: {missing}")
    prototypes = F.normalize(sums / counts[:, None].float(), dim=-1)
    # Match fp16 storage parity of safetensors in qwen3_v0_eval.py
    return prototypes.half().float()


def _predict_rows(
    model: Any,
    tokenizer: Any,
    prototypes: Any,
    known_intents: list[str],
    rows: list[dict[str, Any]],
    device: Any,
    batch_size: int = 16,
    max_length: int = 256,
    compute_explicit_oos: bool = True,
) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    seqs = _label_sequences(tokenizer, [*known_intents, "oos"], EVAL_SYSTEM_PROMPT)
    known_seqs = [seqs[lbl] for lbl in known_intents]
    all_seqs = list(seqs.values())
    oos_seq = seqs["oos"]
    known_trie = _build_prefix_trie(known_seqs, tokenizer.eos_token_id)
    all_trie = _build_prefix_trie(all_seqs, tokenizer.eos_token_id)
    max_new_tokens = max(len(s) for s in known_seqs)
    eos = tokenizer.eos_token_id
    known_set = set(known_intents)

    results: list[dict[str, Any]] = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset : offset + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                _messages(r["text"], EVAL_SYSTEM_PROMPT),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        ).to(device)
        width = encoded.input_ids.shape[1]

        def constraint(_batch_id: int, input_ids: Any) -> list[int]:
            prefix = tuple(int(v) for v in input_ids[width:].tolist())
            return known_trie.get(prefix, [eos])

        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                prefix_allowed_tokens_fn=constraint,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos,
            )
            if compute_explicit_oos:
                forced = torch.tensor(oos_seq[:-1], dtype=torch.long, device=device).repeat(
                    len(batch), 1
                )
                att = torch.cat([encoded.attention_mask, torch.ones_like(forced)], dim=1)
                out = model(
                    input_ids=torch.cat([encoded.input_ids, forced], dim=1),
                    attention_mask=att,
                    position_ids=(att.cumsum(dim=-1) - 1).clamp_min(0),
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
                logits = out.logits
                logp = torch.zeros(len(batch), device=device)
                for tidx, tok in enumerate(oos_seq):
                    cands = all_trie.get(oos_seq[:tidx], [eos])
                    branch = logits[:, width - 1 + tidx, cands]
                    logp += torch.log_softmax(branch.float(), dim=-1)[:, cands.index(tok)]
                explicit_oos = [float(math.exp(max(-60.0, v))) for v in logp.tolist()]
                emb = F.normalize(out.hidden_states[-1][:, width - 1, :].float(), dim=-1)
            else:
                try:
                    out = model(
                        **encoded,
                        output_hidden_states=True,
                        use_cache=False,
                        return_dict=True,
                        logits_to_keep=1,
                    )
                except TypeError:
                    out = model(
                        **encoded,
                        output_hidden_states=True,
                        use_cache=False,
                        return_dict=True,
                    )
                explicit_oos = [0.0] * len(batch)
                emb = F.normalize(out.hidden_states[-1][:, -1, :].float(), dim=-1)
            sims = emb @ prototypes.T
            max_sim = sims.max(dim=-1).values.clamp(-1.0, 1.0)
            dists = (1.0 - max_sim).tolist()

        decoded = tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
        for row, comp, oos_p, dist in zip(batch, decoded, explicit_oos, dists, strict=True):
            lbl = comp.strip()
            valid = lbl in known_set
            results.append(
                {
                    **row,
                    "known_label": lbl if valid else "__invalid__",
                    "is_valid_output": valid,
                    "explicit_oos_score": float(oos_p),
                    "prototype_distance": float(dist),
                }
            )
    return results


def _measure_serving_p95_ms(
    model: Any,
    tokenizer: Any,
    prototypes: Any,
    known_intents: list[str],
    serving_rows: list[dict[str, Any]],
    device: Any,
    max_length: int = 256,
) -> tuple[float, bool]:
    import numpy as np
    import torch

    latencies: list[float] = []
    all_valid = True
    for idx, row in enumerate(serving_rows):
        torch.cuda.synchronize()
        started = time.perf_counter()
        pred = _predict_rows(
            model, tokenizer, prototypes, known_intents, [row], device,
            batch_size=1, max_length=max_length, compute_explicit_oos=True,
        )[0]
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not pred["is_valid_output"] or not math.isfinite(pred["prototype_distance"]):
            all_valid = False
        if idx >= 3:
            latencies.append(elapsed_ms)
    return float(np.quantile(latencies, 0.95)), all_valid


def _select_ood_f1_threshold(
    val_preds: list[dict[str, Any]],
    known_intents: list[str],
    max_known_macro_f1_drop: float = 0.02,
) -> float:
    known_set = set(known_intents)
    known_indices = [i for i, r in enumerate(val_preds) if r["label"] in known_set]

    def calc_f1(tp: dict[str, int], fp: dict[str, int], fn: dict[str, int]) -> float:
        vals = []
        for lbl in known_intents:
            d = 2 * tp[lbl] + fp[lbl] + fn[lbl]
            vals.append(2 * tp[lbl] / d if d else 0.0)
        return sum(vals) / len(vals)

    tp = {l: 0 for l in known_intents}
    fp = {l: 0 for l in known_intents}
    fn = {l: 0 for l in known_intents}
    for i in known_indices:
        exp = val_preds[i]["label"]
        pred = val_preds[i]["known_label"]
        if pred == exp:
            tp[exp] += 1
        else:
            fn[exp] += 1
            if pred in fp:
                fp[pred] += 1
    base_f1 = calc_f1(tp, fp, fn)
    min_f1 = base_f1 - max_known_macro_f1_drop

    grouped: dict[float, list[int]] = defaultdict(list)
    for i, r in enumerate(val_preds):
        grouped[float(r["prototype_distance"])].append(i)
    scores_desc = sorted(grouped, reverse=True)
    ood_total = sum(r["label"] == "oos" for r in val_preds)
    tp_o = fp_o = 0
    fn_o = ood_total
    tn_o = len(val_preds) - ood_total
    best = None

    def consider(tau: float) -> None:
        nonlocal best
        kf1 = calc_f1(tp, fp, fn)
        if kf1 + 1e-12 < min_f1:
            return
        prec = tp_o / (tp_o + fp_o) if tp_o + fp_o else 0.0
        rec = tp_o / (tp_o + fn_o) if tp_o + fn_o else 0.0
        of1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        fpr = fp_o / (fp_o + tn_o) if fp_o + tn_o else 0.0
        key = (of1, rec, -fpr, kf1, tau)
        if best is None or key > best[0]:
            best = (key, tau)

    consider(math.nextafter(scores_desc[0], math.inf))
    for sc in scores_desc:
        for i in grouped[sc]:
            exp = val_preds[i]["label"]
            if exp == "oos":
                tp_o += 1
                fn_o -= 1
            else:
                fp_o += 1
                tn_o -= 1
                pred = val_preds[i]["known_label"]
                if pred == exp:
                    tp[exp] -= 1
                    fn[exp] += 1
                else:
                    if pred in fp:
                        fp[pred] -= 1
        consider(sc)
    return float(best[1])


def _calibrate_threshold(
    model: Any,
    tokenizer: Any,
    prototypes: Any,
    known_intents: list[str],
    validation_pool: list[dict[str, Any]],
    mode: str,
    alpha: float,
    hash_seed: int,
    device: Any,
    batch_size: int = 16,
) -> float:
    known_set = set(known_intents)
    if mode == "budget":
        val_known = [r for r in validation_pool if r["label"] in known_set]
        by_lbl: dict[str, list[str]] = defaultdict(list)
        for r in val_known:
            by_lbl[r["label"]].append(r["sample_id"])
        chosen_ids: set[str] = set()
        for lbl in sorted(known_intents):
            ids = _stable_order(by_lbl[lbl], f"{hash_seed}:rows:{lbl}")
            chosen_ids.update(ids[: len(ids) // 2])
        cal_rows = [r for r in val_known if r["sample_id"] in chosen_ids]
        cal_preds = _predict_rows(
            model, tokenizer, prototypes, known_intents, cal_rows, device,
            batch_size=batch_size, compute_explicit_oos=False,
        )
        return _budget_threshold([r["prototype_distance"] for r in cal_preds], alpha=alpha)
    if mode == "ood_f1":
        val_scope = [r for r in validation_pool if r["label"] in known_set or r["label"] == "oos"]
        val_preds = _predict_rows(
            model, tokenizer, prototypes, known_intents, val_scope, device,
            batch_size=batch_size, compute_explicit_oos=False,
        )
        return _select_ood_f1_threshold(val_preds, sorted(known_intents))
    raise ValueError(f"Unsupported calibration mode: {mode}")


def _cluster_select_window(
    window_events: list[dict[str, Any]],
    review_encoder: Any,
    budget: int,
    audit_fraction: float,
    seed: int,
) -> list[dict[str, Any]]:
    import numpy as np
    from sklearn.cluster import KMeans

    rng = random.Random(seed)
    n = len(window_events)
    audit_count = math.floor(budget * audit_fraction)
    discovery_count = budget - audit_count
    sorted_by_id = sorted(window_events, key=lambda e: e["event_id"])
    audit_events = rng.sample(sorted_by_id, audit_count)
    audit_ids = {e["event_id"] for e in audit_events}
    p_audit = audit_count / n

    pool = sorted(
        (e for e in window_events if e["event_id"] not in audit_ids),
        key=lambda e: (-e["ood_score"], e["confidence"], e["event_id"]),
    )[: 3 * discovery_count]
    raw_vecs = np.asarray(
        list(review_encoder.embed([e["text"] for e in pool], batch_size=64)),
        dtype=np.float32,
    )
    norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
    vecs = raw_vecs / norms
    k = min(math.ceil(discovery_count / 3), len(np.unique(vecs, axis=0)))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(vecs)
    groups = []
    for cl in sorted(set(km.labels_)):
        members = np.flatnonzero(km.labels_ == cl).tolist()
        center = min(
            members,
            key=lambda i: (float(np.linalg.norm(vecs[i] - km.cluster_centers_[cl])), pool[i]["event_id"]),
        )
        groups.append([center] + [i for i in members if i != center])
    groups.sort(key=lambda g: min(g))
    chosen_idx: list[int] = []
    while len(chosen_idx) < discovery_count:
        for grp in groups:
            if grp and len(chosen_idx) < discovery_count:
                chosen_idx.append(grp.pop(0))

    selected: list[dict[str, Any]] = []
    for i in chosen_idx:
        selected.append({"event": pool[i], "stratum": "DISCOVERY", "inclusion_probability": None})
    for ev in audit_events:
        selected.append({"event": ev, "stratum": "RANDOM_AUDIT", "inclusion_probability": p_audit})
    return selected


def _resolve_script_path() -> Path:
    raw = globals().get("__file__")
    if raw:
        candidate = Path(raw).resolve()
        if candidate.is_file():
            return candidate
    fallback = Path("/kaggle/src/script.py")
    if fallback.is_file():
        return fallback
    raise RuntimeError(f"Cannot locate script file for worker subprocess (__file__={raw!r})")


def _run_train_worker(job_path: Path) -> None:
    """Execute one QLoRA continual training cycle in an isolated subprocess (1-GPU or 2-GPU DDP).

    Running Trainer in fresh child process(es) guarantees Linux/CUDA reclaim 100%
    of bitsandbytes/accelerate GPU allocations upon process exit (0 GB creep).
    """
    job = _load_json(job_path)
    stats = _train_continual_candidate(
        base_model_id=str(job["base_model_id"]),
        revision=str(job["revision"]),
        parent_adapter_dir=Path(job["parent_adapter_dir"]),
        train_rows=list(job["train_rows"]),
        val_rows=list(job["val_rows"]),
        old_intents=set(job["old_intents"]),
        all_intents=list(job["all_intents"]),
        output_adapter_dir=Path(job["output_adapter_dir"]),
        seed=int(job["seed"]),
        train_cfg=dict(job["train_cfg"]),
    )
    if int(os.environ.get("RANK", "0")) == 0:
        _write_json(Path(job["result_path"]), stats)


def _train_continual_candidate_isolated(
    base_model_id: str,
    revision: str,
    parent_adapter_dir: Path,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    old_intents: set[str],
    all_intents: list[str],
    output_adapter_dir: Path,
    seed: int,
    train_cfg: dict[str, Any],
    gpu_count: int = 1,
) -> dict[str, Any]:
    job_dir = TEMP_DIR / "train_jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / f"{output_adapter_dir.name}_job.json"
    result_path = job_dir / f"{output_adapter_dir.name}_result.json"
    ckpt_dir = CHECKPOINT_ROOT / output_adapter_dir.name
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    if output_adapter_dir.exists():
        shutil.rmtree(output_adapter_dir)
    output_adapter_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        job_path,
        {
            "base_model_id": base_model_id,
            "revision": revision,
            "parent_adapter_dir": str(parent_adapter_dir),
            "train_rows": train_rows,
            "val_rows": val_rows,
            "old_intents": sorted(old_intents),
            "all_intents": list(all_intents),
            "output_adapter_dir": str(output_adapter_dir),
            "seed": seed,
            "train_cfg": train_cfg,
            "result_path": str(result_path),
        },
    )
    script_path = _resolve_script_path()
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if gpu_count > 1:
        port = 29513 + (
            int(hashlib.sha256(output_adapter_dir.name.encode("utf-8")).hexdigest()[:4], 16) % 500
        )
        accel_bin = shutil.which("accelerate")
        launcher = (
            [accel_bin, "launch"]
            if accel_bin
            else [sys.executable, "-m", "accelerate.commands.launch"]
        )
        command = [
            *launcher,
            "--multi_gpu",
            "--num_processes",
            str(gpu_count),
            "--num_machines",
            "1",
            "--mixed_precision",
            "fp16",
            "--dynamo_backend",
            "no",
            "--main_process_port",
            str(port),
            str(script_path),
            "--train-worker",
            str(job_path),
        ]
    else:
        command = [sys.executable, str(script_path), "--train-worker", str(job_path)]
    print(f"[TRAIN] Launching on {gpu_count} GPU(s): {' '.join(command)}", flush=True)
    subprocess.check_call(command, env=env)
    stats = _load_json(result_path)
    job_path.unlink(missing_ok=True)
    result_path.unlink(missing_ok=True)
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    return stats


def _sample_r10_replay(
    old_pool: list[dict[str, Any]],
    old_intents: set[str],
    per_intent: int,
    oos_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in old_pool:
        if r["label"] in old_intents or r["label"] == "oos":
            groups[r["label"]].append(r)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for lbl in sorted(old_intents):
        vals = list(groups[lbl])
        rng.shuffle(vals)
        selected.extend(vals[: min(per_intent, len(vals))])
    oos_vals = list(groups.get("oos", []))
    rng.shuffle(oos_vals)
    selected.extend(oos_vals[:oos_samples])
    rng.shuffle(selected)
    return selected


def _train_continual_candidate(
    *,
    base_model_id: str,
    revision: str,
    parent_adapter_dir: Path,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    old_intents: set[str],
    all_intents: list[str],
    output_adapter_dir: Path,
    seed: int,
    train_cfg: dict[str, Any],
) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.distributed as dist
    from peft import PeftModel, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        EvalPrediction,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)

    max_length = 256
    tokenizer = AutoTokenizer.from_pretrained(parent_adapter_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def format_row(row: dict[str, Any]) -> dict[str, Any]:
        prompt = _messages(str(row["text"]), TRAIN_SYSTEM_PROMPT)
        prompt_ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        full_ids = tokenizer.apply_chat_template(
            [*prompt, {"role": "assistant", "content": str(row["label"])}],
            tokenize=True,
            add_generation_prompt=False,
        )
        return {"input_ids": full_ids, "response_start": len(prompt_ids)}

    class IntentDS(Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.rows = [format_row(r) for r in rows]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int) -> dict[str, Any]:
            return self.rows[i]

    class Collator:
        def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
            width = min(max(len(e["input_ids"]) for e in examples), max_length)
            ids = torch.full((len(examples), width), tokenizer.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(examples), width), dtype=torch.long)
            lbls = torch.full((len(examples), width), -100, dtype=torch.long)
            for idx, ex in enumerate(examples):
                seq = ex["input_ids"][:max_length]
                start = int(ex["response_start"])
                t = torch.tensor(seq, dtype=torch.long)
                ids[idx, : len(seq)] = t
                att[idx, : len(seq)] = 1
                lbls[idx, start : len(seq)] = t[start:]
            return {"input_ids": ids, "attention_mask": att, "labels": lbls}

    train_ds = IntentDS(train_rows)
    val_ds = IntentDS(val_rows)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        revision=revision,
        quantization_config=quant,
        device_map={"": local_rank},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = PeftModel.from_pretrained(base, parent_adapter_dir, is_trainable=True)

    eval_labels = [*all_intents, "oos", "__invalid__"]
    lbl_to_id = {l: i for i, l in enumerate(eval_labels)}
    val_groups = ["old" if r["label"] in old_intents else "new" for r in val_rows]
    seqs = list(_label_sequences(tokenizer, all_intents, TRAIN_SYSTEM_PROMPT).values())
    trie = _build_prefix_trie(seqs, tokenizer.eos_token_id)
    max_gen_tokens = max(len(s) for s in seqs)
    eos = tokenizer.eos_token_id

    class GenValTrainer(Trainer):
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            prompts = []
            targets = []
            for ids, mask, tgt in zip(
                inputs["input_ids"], inputs["attention_mask"], inputs["labels"], strict=True
            ):
                active = torch.nonzero(tgt != -100).flatten()
                start = int(active[0])
                prompts.append(ids[:start][mask[:start].bool()].tolist())
                lbl = tokenizer.decode(tgt[active].tolist(), skip_special_tokens=True).strip()
                targets.append(lbl_to_id.get(lbl, lbl_to_id["__invalid__"]))
            width = max(len(p) for p in prompts)
            p_ids = torch.tensor(
                [[tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts], device=device
            )
            p_mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)

            def constraint(_bid, gen):
                return trie.get(tuple(int(v) for v in gen[width:].tolist()), [eos])

            with torch.inference_mode():
                gen = self.accelerator.unwrap_model(model).generate(
                    input_ids=p_ids,
                    attention_mask=p_mask,
                    do_sample=False,
                    max_new_tokens=max_gen_tokens,
                    prefix_allowed_tokens_fn=constraint,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos,
                    use_cache=True,
                )
            decoded = tokenizer.batch_decode(gen[:, width:], skip_special_tokens=True)
            preds = [lbl_to_id.get(v.strip(), lbl_to_id["__invalid__"]) for v in decoded]
            return (
                None,
                torch.tensor(preds, device=device)[:, None],
                torch.tensor(targets, device=device)[:, None],
            )

    def macro_f1(trues: list[str], preds: list[str]) -> float:
        scores = []
        for lbl in sorted(set(trues)):
            tp = sum(t == lbl and p == lbl for t, p in zip(trues, preds))
            fp = sum(t != lbl and p == lbl for t, p in zip(trues, preds))
            fn = sum(t == lbl and p != lbl for t, p in zip(trues, preds))
            d = 2 * tp + fp + fn
            scores.append(2 * tp / d if d else 0.0)
        return sum(scores) / len(scores)

    def compute_metrics(ev: EvalPrediction) -> dict[str, float]:
        preds = [eval_labels[int(r[0])] for r in ev.predictions[: len(val_rows)]]
        trues = [str(r["label"]) for r in val_rows]
        old_idx = [i for i, g in enumerate(val_groups) if g == "old"]
        new_idx = [i for i, g in enumerate(val_groups) if g == "new"]
        of1 = macro_f1([trues[i] for i in old_idx], [preds[i] for i in old_idx])
        nf1 = macro_f1([trues[i] for i in new_idx], [preds[i] for i in new_idx])
        harm = 2 * of1 * nf1 / (of1 + nf1) if of1 + nf1 else 0.0
        return {
            "old_macro_f1": of1,
            "new_macro_f1": nf1,
            "harmonic_old_new_macro_f1": harm,
            "checkpoint_score": harm,
        }

    hyper = train_cfg["hyperparameters"]
    # Keep effective batch size = 32 across 1-GPU (8 * 1 * 4) or 2-GPU DDP (8 * 2 * 2)
    target_eff_batch = 32
    per_dev = int(hyper["batch_size_per_gpu"])
    if target_eff_batch % (per_dev * world_size) != 0:
        raise RuntimeError(
            f"Effective batch {target_eff_batch} not divisible by per_dev={per_dev} x world_size={world_size}"
        )
    grad_accum = target_eff_batch // (per_dev * world_size)
    eval_steps = min(100, max(1, math.ceil(len(train_rows) / target_eff_batch)))
    ckpt_dir = CHECKPOINT_ROOT / output_adapter_dir.name

    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=float(hyper["epochs"]),
        per_device_train_batch_size=per_dev,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=grad_accum,
        optim="paged_adamw_8bit",
        learning_rate=float(hyper["learning_rate"]),
        weight_decay=0.01,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_checkpoint_score",
        greater_is_better=True,
        logging_steps=20,
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        seed=seed,
        data_seed=seed,
    )
    trainer = GenValTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=Collator(),
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=int(train_cfg["checkpoint_selection"]["early_stopping_patience"]),
                early_stopping_threshold=0.001,
            )
        ],
    )

    def distributed_max(value: float) -> float:
        if world_size == 1 or not dist.is_initialized():
            return float(value)
        tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return float(tensor.item())

    trainer.accelerator.wait_for_everyone()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(local_rank)
    started = time.time()
    trainer.train()
    train_sec = distributed_max(time.time() - started)
    peak_vram_gb = distributed_max(torch.cuda.max_memory_reserved(local_rank) / 1024**3)
    trainer.save_model(output_adapter_dir)
    trainer.accelerator.wait_for_everyone()
    if is_main:
        tokenizer.save_pretrained(output_adapter_dir)
    best_score = float(trainer.state.best_metric or 0.0)
    trainer.accelerator.wait_for_everyone()
    if hasattr(trainer, "accelerator") and trainer.accelerator is not None:
        trainer.accelerator.free_memory()
    del trainer, model, base, train_ds, val_ds
    _release_gpu(f"after_train_r{rank}" if is_main else "", device_idx=local_rank)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return {
        "training_time_sec": train_sec,
        "peak_train_vram_gb": peak_vram_gb,
        "best_harmonic_f1": best_score,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "world_size": world_size,
    }


def _evaluate_paired_g1_g5(
    *,
    old_slice: list[dict[str, Any]],
    new_slice: list[dict[str, Any]],
    ood_slice: list[dict[str, Any]],
    new_train_counts: dict[str, int],
    invalid_output_rate: float,
    peak_vram_gb: float,
    cand_p95_ms: float,
    champ_p95_ms: float,
    smoke_passed: bool,
    limits: dict[str, float],
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    import numpy as np

    def fast_macro_f1_arrays(
        t_arr: np.ndarray, p_arr: np.ndarray, n_labels: int, idx: np.ndarray | None = None
    ) -> float:
        t = t_arr if idx is None else t_arr[idx]
        p = p_arr if idx is None else p_arr[idx]
        tp = np.bincount(t[t == p], minlength=n_labels)
        pred_cnt = np.bincount(p, minlength=n_labels + 1)[:n_labels]
        true_cnt = np.bincount(t, minlength=n_labels)
        denom = pred_cnt + true_cnt
        return float(np.mean(np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 0.0)))

    def fast_ood_f1_arrays(
        y_arr: np.ndarray, p_arr: np.ndarray, idx: np.ndarray | None = None
    ) -> float:
        y = y_arr if idx is None else y_arr[idx]
        p = p_arr if idx is None else p_arr[idx]
        tp = int(np.count_nonzero(y & p))
        denom = int(np.count_nonzero(y)) + int(np.count_nonzero(p))
        return (2.0 * tp / denom) if denom else 0.0

    def auroc_fpr95(rows: list[dict[str, Any]], field: str) -> tuple[float, float]:
        pos = sum(r["is_ood"] for r in rows)
        neg = len(rows) - pos
        grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[float(r[field])].append(r)
        tp = fp = 0
        prev_fpr = prev_tpr = area = 0.0
        fpr95 = 1.0
        found = False
        for sc in sorted(grouped, reverse=True):
            for r in grouped[sc]:
                if r["is_ood"]:
                    tp += 1
                else:
                    fp += 1
            fpr = fp / neg
            tpr = tp / pos
            area += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
            prev_fpr, prev_tpr = fpr, tpr
            if not found and tpr >= 0.95:
                fpr95 = fpr
                found = True
        return area, fpr95

    def quantile(vals: list[float], p: float) -> float:
        ordered = sorted(vals)
        pos = (len(ordered) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] * (1.0 - (pos - lo)) + ordered[hi] * (pos - lo)

    def strat_groups(rows: list[dict[str, Any]], field: str) -> list[list[int]]:
        g: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(rows):
            g[str(r[field])].append(idx)
        return [g[k] for k in sorted(g)]

    def draw_indices(groups: list[list[int]], rng: random.Random) -> np.ndarray:
        return np.fromiter(
            (rng.choice(grp) for grp in groups for _ in grp), dtype=np.int64
        )

    rng = random.Random(bootstrap_seed)

    old_labels = sorted({str(r["true_label"]) for r in old_slice})
    old_map = {l: i for i, l in enumerate(old_labels)}
    n_old = len(old_labels)
    old_t = np.array([old_map[str(r["true_label"])] for r in old_slice], dtype=np.int64)
    old_ch_p = np.array([old_map.get(str(r["champion_label"]), n_old) for r in old_slice], dtype=np.int64)
    old_ca_p = np.array([old_map.get(str(r["candidate_label"]), n_old) for r in old_slice], dtype=np.int64)
    old_g = strat_groups(old_slice, "true_label")
    old_ch = fast_macro_f1_arrays(old_t, old_ch_p, n_old)
    old_ca = fast_macro_f1_arrays(old_t, old_ca_p, n_old)
    old_d: list[float] = []
    for _ in range(bootstrap_resamples):
        idx = draw_indices(old_g, rng)
        old_d.append(
            fast_macro_f1_arrays(old_t, old_ca_p, n_old, idx)
            - fast_macro_f1_arrays(old_t, old_ch_p, n_old, idx)
        )
    old_est = {"point": old_ca - old_ch, "lower": quantile(old_d, 0.025), "upper": quantile(old_d, 0.975)}

    new_labels = sorted({str(r["true_label"]) for r in new_slice})
    new_map = {l: i for i, l in enumerate(new_labels)}
    n_new = len(new_labels)
    new_t = np.array([new_map[str(r["true_label"])] for r in new_slice], dtype=np.int64)
    new_ca_p = np.array([new_map.get(str(r["candidate_label"]), n_new) for r in new_slice], dtype=np.int64)
    new_g = strat_groups(new_slice, "true_label")
    new_ca = fast_macro_f1_arrays(new_t, new_ca_p, n_new)
    new_v = [
        fast_macro_f1_arrays(new_t, new_ca_p, n_new, draw_indices(new_g, rng))
        for _ in range(bootstrap_resamples)
    ]
    new_est = {"point": new_ca, "lower": quantile(new_v, 0.025), "upper": quantile(new_v, 0.975)}

    ood_y = np.array([bool(r["is_ood"]) for r in ood_slice], dtype=np.bool_)
    ood_ch_p = np.array([bool(r["champion_is_ood"]) for r in ood_slice], dtype=np.bool_)
    ood_ca_p = np.array([bool(r["candidate_is_ood"]) for r in ood_slice], dtype=np.bool_)
    ood_g = strat_groups(ood_slice, "is_ood")
    ood_ch = fast_ood_f1_arrays(ood_y, ood_ch_p)
    ood_ca = fast_ood_f1_arrays(ood_y, ood_ca_p)
    ood_d: list[float] = []
    for _ in range(bootstrap_resamples):
        idx = draw_indices(ood_g, rng)
        ood_d.append(
            fast_ood_f1_arrays(ood_y, ood_ca_p, idx) - fast_ood_f1_arrays(ood_y, ood_ch_p, idx)
        )
    ood_est = {"point": ood_ca - ood_ch, "lower": quantile(ood_d, 0.025), "upper": quantile(ood_d, 0.975)}

    ch_auroc, ch_fpr95 = auroc_fpr95(ood_slice, "champion_score")
    ca_auroc, ca_fpr95 = auroc_fpr95(ood_slice, "candidate_score")
    neg_rows = [r for r in ood_slice if not r["is_ood"]]
    ca_fp = sum(bool(r["candidate_is_ood"]) for r in neg_rows)
    known_fpr = ca_fp / len(neg_rows)
    known_fpr_upper = _wilson_upper_one_sided(ca_fp, len(neg_rows), 0.95)
    lat_ratio = cand_p95_ms / champ_p95_ms

    new_eval_counts = Counter(r["true_label"] for r in new_slice)
    gates = {
        "G1_data": {
            "new_samples": bool(new_train_counts) and min(new_train_counts.values()) >= 5,
            "new_val_samples": bool(new_eval_counts) and min(new_eval_counts.values()) >= 10,
        },
        "G2_old": {"paired_delta_lcb": old_est["lower"] >= -float(limits["old_f1_margin"])},
        "G3_new": {"macro_f1_lcb": new_est["lower"] >= float(limits["new_f1_floor"])},
        "G4_ood": {
            "paired_f1_delta_lcb": ood_est["lower"] >= -float(limits["ood_f1_drop_margin"]),
            "fpr95_delta": (ca_fpr95 - ch_fpr95) <= float(limits["fpr95_increase_margin"]),
            "known_fpr_upper": known_fpr_upper <= float(limits["known_fpr_budget"]),
        },
        "G5_serving": {
            "invalid_output": invalid_output_rate <= 0.0,
            "peak_vram": peak_vram_gb <= 15.0,
            "p95_latency_ratio": lat_ratio <= float(limits["p95_latency_ratio"]),
            "smoke": smoke_passed,
        },
    }
    reasons = [f"{g}:{k}" for g, checks in gates.items() for k, ok in checks.items() if not ok]
    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "gates": gates,
        "old_champion_f1": old_ch,
        "old_candidate_f1": old_ca,
        "old_delta": old_est,
        "new_candidate_f1": new_est,
        "ood_champion_f1": ood_ch,
        "ood_candidate_f1": ood_ca,
        "ood_delta": ood_est,
        "ood_champion_auroc": ch_auroc,
        "ood_candidate_auroc": ca_auroc,
        "ood_champion_fpr95": ch_fpr95,
        "ood_candidate_fpr95": ca_fpr95,
        "ood_candidate_known_fpr": known_fpr,
        "ood_candidate_known_fpr_upper": known_fpr_upper,
        "serving": {
            "invalid_output_rate": invalid_output_rate,
            "peak_vram_gb": peak_vram_gb,
            "champion_p95_latency_ms": champ_p95_ms,
            "candidate_p95_latency_ms": cand_p95_ms,
            "p95_latency_ratio": lat_ratio,
        },
    }


def main() -> None:
    _install_dependencies()
    import torch
    from fastembed import TextEmbedding

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    gpu_count = torch.cuda.device_count()
    if gpu_count < 1:
        raise RuntimeError("CUDA GPU required")
    device_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    worker_script = _resolve_script_path()
    print(
        f"[INIT] Attached {gpu_count} CUDA GPU(s): {device_names} | worker={worker_script}",
        flush=True,
    )
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)

    seed = int(CONFIG["seed"])
    cal_policy = str(CONFIG["calibration_policy"])
    protocol = CONFIG["protocol"]
    retrain_cfg = protocol["retrain"]
    sel_cfg = retrain_cfg["selected"]
    window_size = int(sel_cfg["window_size"])
    review_budget = int(sel_cfg["review_budget_per_window"])
    audit_fraction = float(retrain_cfg["review"]["audit_fraction"])
    low_conf_thr = float(retrain_cfg["monitoring"]["low_confidence_threshold"])
    baseline = protocol["monitoring_baseline"]
    alpha = float(protocol["candidate_calibration"]["alpha"])
    promo_limits = protocol["promotion"]["limits"]
    train_cfg = protocol["training"]
    replay_per_old = int(train_cfg["data"]["replay_per_old_intent"])
    replay_oos = int(train_cfg["data"]["replay_oos_samples"])
    base_model_id = CONFIG["parent_artifact"]["base_model"]
    base_revision = CONFIG["parent_artifact"]["base_model_revision"]

    data = _unpack_data()
    registry = data["label_registry"]
    intent_to_origin = registry["intent_to_origin_stage"]
    intent_to_domain = registry["intent_to_domain"]
    initial_train = data["initial_train"]
    stream_rows = data["stream"]
    oracle_by_id = {r["event_id"]: r for r in data["oracle"]}
    val_pool = data["validation_pool"]
    test_pool = data["test_pool"]

    v0_bundle = _find_v0_bundle()
    v0_adapter = ADAPTERS_DIR / f"v0-seed{seed}"
    if v0_adapter.exists():
        shutil.rmtree(v0_adapter)
    shutil.copytree(v0_bundle / "adapter", v0_adapter)

    review_encoder = TextEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        threads=2,
        providers=["CPUExecutionProvider"],
    )

    # Initialize Champion V0
    champ_version = f"qwen3-v0-90-seed{seed}"
    champ_adapter = v0_adapter
    champ_intents = sorted(registry["known_intents_after_stage"]["stage0"])
    champ_train_pool = list(initial_train)  # includes 25 OOS for R10 replay
    champ_proto_rows = [r for r in initial_train if r["label"] != "oos"]

    v0_cal_mode = "ood_f1" if cal_policy == "v0_ood_f1_then_budget" else "budget"
    print(f"[INIT] Loading V0 adapter from {v0_adapter} (seed={seed}, v0_cal={v0_cal_mode})")
    model, tokenizer = _load_eval_model(base_model_id, base_revision, champ_adapter, device)
    champ_prototypes = _extract_prototypes(model, tokenizer, champ_proto_rows, champ_intents, device)
    champ_threshold = _calibrate_threshold(
        model, tokenizer, champ_prototypes, champ_intents, val_pool,
        mode=v0_cal_mode, alpha=alpha, hash_seed=seed, device=device,
    )
    serving_val_rows = [r for r in val_pool if r["label"] in set(champ_intents)][:43]
    champ_p95_ms, _ = _measure_serving_p95_ms(
        model, tokenizer, champ_prototypes, champ_intents, serving_val_rows, device
    )
    print(f"[INIT] V0 threshold={champ_threshold:.6f}, p95={champ_p95_ms:.1f}ms")

    # Cache champion test predictions per (champ_version, scope_key) to avoid redundant GPU inference
    champ_test_cache: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    # Continual loop state
    accumulator: dict[str, dict[str, Any]] = {}  # label -> {first_seen_window, samples: {sid: row}}
    pending: list[dict[str, Any]] = []
    resolved_reviews: list[dict[str, Any]] = []
    selected_total = 0
    alerts = 0
    last_retrain_seq = 0
    last_retrain_win = 0
    last_failed_payload: str | None = None
    cycles: list[dict[str, Any]] = []
    resume_by_cycle: dict[int, dict[str, Any]] = {
        int(c["cycle"]): c for c in CONFIG.get("resume_rejected_cycles", [])
    }
    if resume_by_cycle:
        print(
            f"[INIT] Verified resume mode enabled for rejected cycles: "
            f"{sorted(resume_by_cycle)}"
        )
    cand_counter = 0
    total_train_sec = 0.0
    run_started = time.time()
    model_request_counts: Counter[str] = Counter()

    # Process stream in 250-request windows; if promotion occurs mid-window, only remaining events
    # after promotion use the new champion (exact event-level chronology!).
    current_window: list[dict[str, Any]] = []
    stream_idx = 0
    n_stream = len(stream_rows)
    window_pred_buffer: dict[str, dict[str, Any]] = {}

    def ensure_buffered_predictions(start_idx: int) -> None:
        """Batch-infer up to the end of the current 250-request window with current champion."""
        nonlocal window_pred_buffer
        end_of_win = min(n_stream, ((start_idx // window_size) + 1) * window_size)
        missing = [stream_rows[i] for i in range(start_idx, end_of_win) if stream_rows[i]["event_id"] not in window_pred_buffer]
        if not missing:
            return
        preds = _predict_rows(
            model, tokenizer, champ_prototypes, champ_intents, missing, device,
            batch_size=16, compute_explicit_oos=True,
        )
        for p in preds:
            window_pred_buffer[p["event_id"]] = p

    while stream_idx < n_stream:
        ensure_buffered_predictions(stream_idx)
        src = stream_rows[stream_idx]
        sequence = stream_idx + 1
        pred = window_pred_buffer.pop(src["event_id"])
        score = float(pred["prototype_distance"])
        conf = 1.0 - float(pred["explicit_oos_score"])
        ev = {
            "event_id": src["event_id"],
            "timestamp": src["timestamp"],
            "text": src["text"],
            "predicted_label": pred["known_label"],
            "confidence": conf,
            "ood_score": score,
            "is_ood": score >= champ_threshold,
            "model_version": champ_version,
        }
        model_request_counts[champ_version] += 1
        current_window.append(ev)

        if len(current_window) == window_size:
            win_num = sequence // window_size
            win_id = f"window-{win_num:04d}"
            same_champ = all(e["model_version"] == champ_version for e in current_window)
            oos_rate = sum(e["is_ood"] for e in current_window) / window_size
            low_conf_rate = sum(e["confidence"] < low_conf_thr for e in current_window) / window_size
            anomalous = (
                oos_rate > baseline["oos_rate_threshold"]
                or low_conf_rate > baseline["low_conf_rate_threshold"]
            )
            alerts = alerts + 1 if (anomalous and same_champ) else 0
            selected = _cluster_select_window(
                current_window, review_encoder, review_budget, audit_fraction, seed + win_num
            )
            selected_total += len(selected)
            pending.append(
                {
                    "win_num": win_num,
                    "win_id": win_id,
                    "oos_rate": oos_rate,
                    "low_conf_rate": low_conf_rate,
                    "alerts": alerts,
                    "cohort": list(current_window),
                    "selected": selected,
                }
            )
            current_window = []

        # Process mature review cohorts (all 50 selected items due)
        while pending and all(
            oracle_by_id[item["event"]["event_id"]]["label_release_sequence"] <= sequence
            for item in pending[0]["selected"]
        ):
            job = pending.pop(0)
            win_num = job["win_num"]
            win_id = job["win_id"]
            cohort = job["cohort"]
            champ_set = set(champ_intents)
            win_reviews = []
            for item in job["selected"]:
                e = item["event"]
                true_lbl = str(oracle_by_id[e["event_id"]]["true_intent"])
                res = (
                    "TRUE_OOS"
                    if true_lbl == "oos"
                    else "EXISTING_INTENT"
                    if true_lbl in champ_set
                    else "NEW_INTENT"
                )
                rec = {
                    "sample_id": e["event_id"],
                    "stratum": item["stratum"],
                    "result": res,
                    "source_model_version": e["model_version"],
                    "predicted_label": e["predicted_label"],
                    "resolved_label": true_lbl,
                    "inclusion_probability": item["inclusion_probability"],
                    "released_at_sequence": sequence,
                    "review_window_id": win_id,
                }
                resolved_reviews.append(rec)
                win_reviews.append(rec)
                if res == "NEW_INTENT":
                    entry = accumulator.setdefault(
                        true_lbl, {"first_seen_window": win_num, "samples": {}}
                    )
                    entry["samples"][e["event_id"]] = {
                        "sample_id": e["event_id"],
                        "text": e["text"],
                        "label": true_lbl,
                        "domain": intent_to_domain[true_lbl],
                    }

            if any(e["model_version"] != champ_version for e in cohort):
                continue

            # Evaluate exact 3-condition task-free retrain policy
            counts = {lbl: len(info["samples"]) for lbl, info in sorted(accumulator.items())}
            n_min = int(sel_cfg["min_train_samples_per_new_intent"])
            ready_intents = sorted(lbl for lbl, c in counts.items() if c >= n_min)
            ready_samples = sum(counts[lbl] for lbl in ready_intents)
            data_ready = bool(ready_intents) and ready_samples >= int(sel_cfg["min_total_new_train_samples"])

            audit_revs = [r for r in win_reviews if r["stratum"] == "RANDOM_AUDIT"]
            traffic_impact = False
            if len(audit_revs) >= int(retrain_cfg["traffic_estimation"]["min_random_audit_reviews"]):
                weights = [1.0 / float(r["inclusion_probability"]) for r in audit_revs]
                unsupported_w = sum(
                    w for w, r in zip(weights, audit_revs) if r["result"] != "EXISTING_INTENT"
                )
                w_sum = sum(weights)
                n_eff = (w_sum * w_sum) / sum(w * w for w in weights)
                lcb, _ = _wilson_interval((unsupported_w / w_sum) * n_eff, n_eff, 0.95)
                traffic_impact = lcb >= float(sel_cfg["unsupported_traffic_threshold"])

            ages = {lbl: win_num - int(accumulator[lbl]["first_seen_window"]) for lbl in ready_intents}
            max_wait_reached = bool(ready_intents) and max(ages.values(), default=0) >= int(
                sel_cfg["max_ready_wait_windows"]
            )
            signal = traffic_impact or max_wait_reached
            payload_hash = _canonical_sha256(
                {
                    "champion": champ_version,
                    "ready": {
                        lbl: sorted(accumulator[lbl]["samples"].keys()) for lbl in ready_intents
                    },
                }
            )
            cooldown_ok = (sequence - last_retrain_seq) >= int(
                sel_cfg["min_requests_since_last_retrain"]
            ) and (win_num - last_retrain_win) >= int(sel_cfg["cooldown_windows"])
            changed_evidence = payload_hash != last_failed_payload

            if not (data_ready and signal and cooldown_ok and changed_evidence):
                continue

            # Trigger continual QLoRA candidate cycle!
            cand_counter += 1
            cand_version = f"qwen3-seed{seed}-cand{cand_counter}-s{sequence}"
            print(
                f"\n[CYCLE {cand_counter}] seq={sequence} ({win_id}): "
                f"{len(champ_intents)} old + {len(ready_intents)} new ({ready_samples} samples)"
            )
            if cand_counter in resume_by_cycle:
                prev = resume_by_cycle[cand_counter]
                if (
                    bool(prev.get("accepted")) is not False
                    or int(prev["sequence"]) != sequence
                    or str(prev["window_id"]) != win_id
                    or int(prev["old_intents"]) != len(champ_intents)
                    or int(prev["new_intents"]) != len(ready_intents)
                    or int(prev["new_train_samples"]) != ready_samples
                ):
                    raise RuntimeError(
                        f"Resume cycle {cand_counter} mismatch: expected "
                        f"(seq={sequence}, win={win_id}, old={len(champ_intents)}, "
                        f"new={len(ready_intents)}, samples={ready_samples}), got {prev}"
                    )
                cycles.append(prev)
                _write_json(OUT_DIR / f"cycle_{cand_counter:02d}_s{sequence}.json", prev)
                total_train_sec += float(prev.get("training", {}).get("training_time_sec", 0.0))
                last_failed_payload = payload_hash
                last_retrain_seq = sequence
                last_retrain_win = sequence // window_size
                print(
                    f"[CYCLE {cand_counter}] RESUMED verified rejected cycle "
                    f"(reasons={prev['reasons']})"
                )
                continue

            # Release serving model before training to free GPU VRAM cleanly
            model = tokenizer = champ_prototypes = None
            _release_gpu(f"c{cand_counter}_pre_train")

            new_train_rows = [
                row
                for lbl in ready_intents
                for row in accumulator[lbl]["samples"].values()
            ]
            replay_rows = _sample_r10_replay(
                champ_train_pool, set(champ_intents), replay_per_old, replay_oos, seed=seed
            )
            cand_intents = sorted(set(champ_intents) | set(ready_intents))
            cand_val_rows = [r for r in val_pool if r["label"] in set(cand_intents)]
            cand_adapter_dir = ADAPTERS_DIR / cand_version

            train_stats = _train_continual_candidate_isolated(
                base_model_id=base_model_id,
                revision=base_revision,
                parent_adapter_dir=champ_adapter,
                train_rows=[*new_train_rows, *replay_rows],
                val_rows=cand_val_rows,
                old_intents=set(champ_intents),
                all_intents=cand_intents,
                output_adapter_dir=cand_adapter_dir,
                seed=seed,
                train_cfg=train_cfg,
                gpu_count=gpu_count,
            )
            _release_gpu(f"c{cand_counter}_post_train_return")
            total_train_sec += train_stats["training_time_sec"]
            print(
                f"[CYCLE {cand_counter}] Trained in {train_stats['training_time_sec']/60:.2f} min, "
                f"best H_old,new={train_stats['best_harmonic_f1']:.4f}"
            )

            # Build candidate prototypes & lock candidate threshold (mode b: budget_threshold)
            cand_proto_rows = [*champ_proto_rows, *new_train_rows]
            cand_model, cand_tok = _load_eval_model(
                base_model_id, base_revision, cand_adapter_dir, device
            )
            torch.cuda.reset_peak_memory_stats(0)
            cand_prototypes = _extract_prototypes(
                cand_model, cand_tok, cand_proto_rows, cand_intents, device
            )
            cand_threshold = _calibrate_threshold(
                cand_model, cand_tok, cand_prototypes, cand_intents, val_pool,
                mode="budget", alpha=alpha, hash_seed=seed, device=device,
            )

            # Paired evaluation scope & slicing
            scope_key = "stage1" if sequence <= 2000 else "stage2" if sequence <= 4000 else "stage3"
            eval_labels = set(registry["known_intents_after_stage"][scope_key])
            old_set = set(champ_intents)
            new_set = set(ready_intents)
            future_set = eval_labels - old_set - new_set

            grouped_test: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in test_pool:
                if r["label"] in eval_labels | {"oos"}:
                    grouped_test[r["label"]].append(r)

            scope_test_rows: list[dict[str, Any]] = []
            for lbl, rows_l in sorted(grouped_test.items()):
                for idx, r in enumerate(sorted(rows_l, key=lambda x: x["sample_id"])):
                    grp = "old" if lbl in old_set and idx < 15 else "new" if lbl in new_set else "ood"
                    scope_test_rows.append(
                        {
                            **r,
                            "evaluation_slice": grp,
                            "reference_is_ood": lbl in future_set or lbl == "oos",
                        }
                    )
            all_train_union = [*champ_train_pool, *new_train_rows]
            t_ids = {str(r.get("sample_id", r.get("source_sample_id", ""))) for r in all_train_union}
            t_texts = {str(r["text"]).strip().casefold() for r in all_train_union}
            scope_test_rows = [
                r
                for r in scope_test_rows
                if r["sample_id"] not in t_ids and r["text"].strip().casefold() not in t_texts
            ]

            cand_test_list = _predict_rows(
                cand_model, cand_tok, cand_prototypes, cand_intents, scope_test_rows, device,
                batch_size=16, compute_explicit_oos=False,
            )
            cand_test_by_id = {r["sample_id"]: r for r in cand_test_list}
            cand_p95_ms, cand_smoke_ok = _measure_serving_p95_ms(
                cand_model, cand_tok, cand_prototypes, cand_intents, serving_val_rows, device
            )
            cand_peak_eval_vram = float(torch.cuda.max_memory_reserved(0) / 1024**3)
            cand_model = cand_tok = cand_prototypes = None
            _release_gpu(f"c{cand_counter}_post_cand_eval")

            # Evaluate or reuse cached champion test predictions for (champ_version, scope_key)
            cache_key = (champ_version, scope_key)
            if cache_key not in champ_test_cache:
                cm, ct = _load_eval_model(base_model_id, base_revision, champ_adapter, device)
                cp = _extract_prototypes(cm, ct, champ_proto_rows, champ_intents, device)
                full_scope_rows = [
                    r for r in test_pool if r["label"] in eval_labels | {"oos"}
                ]
                ch_preds = _predict_rows(
                    cm, ct, cp, champ_intents, full_scope_rows, device,
                    batch_size=16, compute_explicit_oos=False,
                )
                champ_test_cache[cache_key] = {r["sample_id"]: r for r in ch_preds}
                cm = ct = cp = None
                _release_gpu(f"c{cand_counter}_post_champ_eval")
            champ_test_by_id = champ_test_cache[cache_key]

            old_slice, new_slice, ood_slice = [], [], []
            invalid_count = 0
            for r in scope_test_rows:
                sid = r["sample_id"]
                ch_r = champ_test_by_id[sid]
                ca_r = cand_test_by_id[sid]
                if not ca_r["is_valid_output"]:
                    invalid_count += 1
                ch_ood = float(ch_r["prototype_distance"]) >= champ_threshold
                ca_ood = float(ca_r["prototype_distance"]) >= cand_threshold
                ch_pred = "oos" if ch_ood else ch_r["known_label"]
                ca_pred = "oos" if ca_ood else ca_r["known_label"]
                grp = r["evaluation_slice"]
                if grp == "old":
                    old_slice.append(
                        {
                            "sample_id": sid,
                            "true_label": r["label"],
                            "champion_label": ch_pred,
                            "candidate_label": ca_pred,
                        }
                    )
                elif grp == "new":
                    new_slice.append(
                        {"sample_id": sid, "true_label": r["label"], "candidate_label": ca_pred}
                    )
                else:
                    ood_slice.append(
                        {
                            "sample_id": sid,
                            "is_ood": bool(r["reference_is_ood"]),
                            "champion_score": float(ch_r["prototype_distance"]),
                            "candidate_score": float(ca_r["prototype_distance"]),
                            "champion_is_ood": ch_ood,
                            "candidate_is_ood": ca_ood,
                        }
                    )

            promo = _evaluate_paired_g1_g5(
                old_slice=old_slice,
                new_slice=new_slice,
                ood_slice=ood_slice,
                new_train_counts=dict(Counter(r["label"] for r in new_train_rows)),
                invalid_output_rate=invalid_count / len(scope_test_rows),
                peak_vram_gb=cand_peak_eval_vram,
                cand_p95_ms=cand_p95_ms,
                champ_p95_ms=champ_p95_ms,
                smoke_passed=cand_smoke_ok,
                limits=promo_limits,
            )
            cycle_record = {
                "cycle": cand_counter,
                "sequence": sequence,
                "window_id": win_id,
                "scope": scope_key,
                "old_intents": len(champ_intents),
                "new_intents": len(ready_intents),
                "new_train_samples": len(new_train_rows),
                "champion_threshold": champ_threshold,
                "candidate_threshold": cand_threshold,
                "training": train_stats,
                **promo,
            }
            cycles.append(cycle_record)
            _write_json(OUT_DIR / f"cycle_{cand_counter:02d}_s{sequence}.json", cycle_record)
            print(
                f"[CYCLE {cand_counter}] accepted={promo['accepted']} reasons={promo['reasons']} | "
                f"Old={promo['old_champion_f1']*100:.2f}->{promo['old_candidate_f1']*100:.2f} | "
                f"New={promo['new_candidate_f1']['point']*100:.2f} | "
                f"OOD={promo['ood_champion_f1']*100:.2f}->{promo['ood_candidate_f1']*100:.2f} "
                f"(delta={promo['ood_delta']['point']*100:+.2f} "
                f"[{promo['ood_delta']['lower']*100:+.2f}, {promo['ood_delta']['upper']*100:+.2f}])"
            )

            if promo["accepted"]:
                champ_version = cand_version
                champ_adapter = cand_adapter_dir
                champ_intents = cand_intents
                champ_train_pool = [*champ_train_pool, *new_train_rows]
                champ_proto_rows = cand_proto_rows
                champ_threshold = cand_threshold
                champ_p95_ms = cand_p95_ms
                serving_val_rows = [r for r in val_pool if r["label"] in set(champ_intents)][:43]
                # Rollover accumulator: keep confirmed intents not in new champion schema
                accumulator = {
                    lbl: info for lbl, info in accumulator.items() if lbl not in set(champ_intents)
                }
                alerts = 0
                last_failed_payload = None
                last_retrain_seq = sequence
                last_retrain_win = sequence // window_size
                # Discard buffered stream predictions made by the previous champion!
                window_pred_buffer = {}
            else:
                last_failed_payload = payload_hash
                last_retrain_seq = sequence
                last_retrain_win = sequence // window_size
                if cand_adapter_dir.exists():
                    shutil.rmtree(cand_adapter_dir)

            # Reload active champion for continued stream serving
            model, tokenizer = _load_eval_model(base_model_id, base_revision, champ_adapter, device)
            champ_prototypes = _extract_prototypes(
                model, tokenizer, champ_proto_rows, champ_intents, device
            )
            _write_json(
                OUT_DIR / "progress_summary.json",
                {
                    "seed": seed,
                    "calibration_policy": cal_policy,
                    "last_sequence": sequence,
                    "champion_version": champ_version,
                    "served_intents": len(champ_intents),
                    "cycles_completed": len(cycles),
                    "cycles": cycles,
                },
            )

        stream_idx += 1

    # Save final summary and final champion adapter
    served_set = set(champ_intents)
    coverage_by_origin = {}
    for stage in ("stage0", "stage1", "stage2", "stage3"):
        stage_lbls = [lbl for lbl, orig in intent_to_origin.items() if orig == stage]
        coverage_by_origin[stage] = {
            "total": len(stage_lbls),
            "served": sum(lbl in served_set for lbl in stage_lbls),
            "unserved_ge5": sum(
                lbl not in served_set and len(accumulator.get(lbl, {}).get("samples", {})) >= 5
                for lbl in stage_lbls
            ),
            "unserved_lt5": sum(
                lbl not in served_set and len(accumulator.get(lbl, {}).get("samples", {})) < 5
                for lbl in stage_lbls
            ),
        }

    final_summary = {
        "seed": seed,
        "calibration_policy": cal_policy,
        "completed_at": datetime.now(UTC).isoformat(),
        "events_processed": n_stream,
        "review_selected": selected_total,
        "review_resolved": len(resolved_reviews),
        "review_pending": selected_total - len(resolved_reviews),
        "cycles_triggered": len(cycles),
        "promoted_cycles": sum(c["accepted"] for c in cycles),
        "rejected_cycles": sum(not c["accepted"] for c in cycles),
        "rejected_g4": sum(
            (not c["accepted"]) and any(r.startswith("G4_ood:") for r in c["reasons"])
            for c in cycles
        ),
        "final_served_intents": len(served_set),
        "new_intents_accepted": len(served_set) - 90,
        "final_coverage_pct": 100.0 * len(served_set) / 150.0,
        "new_coverage_pct": 100.0 * (len(served_set) - 90) / 60.0,
        "coverage_by_origin": coverage_by_origin,
        "final_champion": champ_version,
        "final_threshold": champ_threshold,
        "total_training_time_sec": total_train_sec,
        "total_wall_time_sec": time.time() - run_started,
        "model_request_counts": dict(model_request_counts),
        "cycles": cycles,
    }
    _write_json(OUT_DIR / "final_summary.json", final_summary)
    _write_jsonl(OUT_DIR / "resolved_reviews.jsonl", resolved_reviews)
    final_adapter_out = OUT_DIR / "final_champion_adapter"
    if final_adapter_out.exists():
        shutil.rmtree(final_adapter_out)
    shutil.copytree(champ_adapter, final_adapter_out)
    print(json.dumps({k: v for k, v in final_summary.items() if k != "cycles"}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--train-worker":
        _run_train_worker(Path(sys.argv[2]))
    else:
        main()
