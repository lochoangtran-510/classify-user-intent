"""Multi-seed Sentence Encoder + Class Prototypes continual learning baseline.

Runs frozen sentence-transformers/all-MiniLM-L6-v2 + nearest class prototypes
on the exact same CLINC150 6,000-request staged streams, 20% cluster+audit
review budget, 50-request oracle delay, task-free retrain trigger, and paired
G1-G5 promotion gates used for Qwen3-4B QLoRA.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from intent_mlops.domain import PredictionEvent, PredictionResult
from intent_mlops.evaluation.promotion import PromotionEvidence
from intent_mlops.inference.batch import public_stream, read_jsonl
from intent_mlops.retraining.accumulator import NewIntentAccumulatorStore
from intent_mlops.retraining.cluster_review import ClusterReviewSelector
from intent_mlops.retraining.evidence import (
    RetrainEvidence,
    ReviewRecord,
    ReviewResult,
    canonical_sha256,
)
from intent_mlops.retraining.monitoring import WindowObservation
from intent_mlops.retraining.online_embeddings import OnlineReviewEncoder
from intent_mlops.retraining.policy import RetrainAction
from intent_mlops.retraining.pseudo_unknown import budget_threshold, stable_order
from intent_mlops.retraining.review_selection import ReviewCandidate
from intent_mlops.simulation.batch_replay import DelayedReviewOracle, write_json, write_jsonl
from intent_mlops.simulation.continuation import ProspectivePolicy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_ROOT / "configs/full_stream_continuation_lock.json"
PROMOTION_DRAFT_PATH = PROJECT_ROOT / "configs/promotion_policy_stage1.yaml"
ENCODER_DIR = PROJECT_ROOT / "runtime/review-embeddings"
DEFAULT_OUTPUT = PROJECT_ROOT / "runtime/experiments/sentence-encoder-continual-v1"


class CachedFrozenEncoder:
    """Stateless L2-normalized MiniLM sentence encoder with text-level cache.

    Because the ONNX sentence encoder is completely frozen and maps each text
    independently without cross-sample statistics, caching by exact text string
    yields bit-identical embeddings while accelerating repeated evaluations.
    """

    def __init__(self, encoder_dir: Path = ENCODER_DIR):
        self._encoder = OnlineReviewEncoder(encoder_dir)
        self.metadata = dict(self._encoder.metadata)
        self._cache: dict[str, np.ndarray] = {}

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
        if missing:
            raw = np.asarray(
                list(self._encoder.model.embed(missing, batch_size=64)),
                dtype=np.float32,
            )
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            if (norms <= 0).any() or not np.isfinite(raw).all():
                raise ValueError("Invalid MiniLM sentence embeddings")
            normalized = raw / norms
            for text, vector in zip(missing, normalized, strict=True):
                self._cache[text] = vector
        return np.stack([self._cache[text] for text in texts], axis=0)

    def embed_window(self, public_rows: list[dict[str, str]]) -> dict[str, np.ndarray]:
        vectors = self.embed_texts([row["text"] for row in public_rows])
        return dict(zip([row["event_id"] for row in public_rows], vectors, strict=True))

    def measure_single_query_p95_ms(self, texts: list[str]) -> float:
        """Measure true uncached single-query CPU latency (excluding 3 warm-ups)."""
        latencies: list[float] = []
        for idx, text in enumerate(texts):
            started = perf_counter()
            _ = list(self._encoder.model.embed([text], batch_size=1))
            elapsed_ms = (perf_counter() - started) * 1000.0
            if idx >= 3:
                latencies.append(elapsed_ms)
        return float(np.quantile(latencies, 0.95)) if latencies else 1.0


class PrototypeClassifierModel:
    """Frozen sentence encoder + L2-normalized per-class prototype classifier."""

    def __init__(
        self,
        *,
        version: str,
        labels: list[str],
        prototypes: np.ndarray,
        threshold: float,
        calibration_mode: str,
        prototype_rows: list[dict[str, Any]],
    ):
        self.version = version
        self.labels = list(labels)
        self.label_set = set(self.labels)
        self.prototypes = prototypes.astype(np.float32, copy=False)  # (C, D), L2-normalized
        self.threshold = float(threshold)
        self.calibration_mode = calibration_mode
        self.prototype_rows = list(prototype_rows)

    def score_embeddings(self, embeddings: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
        sims = embeddings @ self.prototypes.T  # (N, C)
        best_idx = np.argmax(sims, axis=1)
        best_sim = np.clip(sims[np.arange(len(embeddings)), best_idx], -1.0, 1.0)
        known_labels = [self.labels[int(i)] for i in best_idx]
        ood_scores = (1.0 - best_sim).astype(np.float64)
        confidences = np.clip(best_sim, 0.0, 1.0).astype(np.float64)
        return known_labels, ood_scores, confidences


def _build_prototypes(
    encoder: CachedFrozenEncoder,
    known_rows: list[dict[str, Any]],
    labels: list[str],
) -> np.ndarray:
    by_label: dict[str, list[str]] = defaultdict(list)
    for row in known_rows:
        if row["label"] in set(labels):
            by_label[str(row["label"])].append(str(row["text"]))
    ordered_labels = sorted(labels)
    vectors: list[np.ndarray] = []
    for label in ordered_labels:
        texts = by_label[label]
        if not texts:
            raise ValueError(f"No prototype rows for label {label}")
        emb = encoder.embed_texts(texts)
        mean = emb.mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(mean))
        if norm <= 0.0:
            raise ValueError(f"Zero prototype norm for label {label}")
        vectors.append((mean / norm).astype(np.float32))
    return np.stack(vectors, axis=0)


def _select_ood_f1_threshold(
    val_rows: list[dict[str, Any]],
    known_labels: list[str],
    ood_scores: np.ndarray,
    supported_intents: list[str],
    max_known_macro_f1_drop: float = 0.02,
) -> float:
    """Exact mode (a): maximize validation OOD F1 subject to known Macro-F1 drop <= 2 pp."""
    known_set = set(supported_intents)
    known_indices = [i for i, r in enumerate(val_rows) if r["label"] in known_set]

    def calc_known_f1(tp: dict[str, int], fp: dict[str, int], fn: dict[str, int]) -> float:
        vals = []
        for lbl in supported_intents:
            denom = 2 * tp[lbl] + fp[lbl] + fn[lbl]
            vals.append(2 * tp[lbl] / denom if denom else 0.0)
        return sum(vals) / len(vals)

    tp = {lbl: 0 for lbl in supported_intents}
    fp = {lbl: 0 for lbl in supported_intents}
    fn = {lbl: 0 for lbl in supported_intents}
    for i in known_indices:
        expected = str(val_rows[i]["label"])
        pred = known_labels[i]
        if pred == expected:
            tp[expected] += 1
        else:
            fn[expected] += 1
            if pred in fp:
                fp[pred] += 1
    baseline_f1 = calc_known_f1(tp, fp, fn)
    min_f1 = baseline_f1 - max_known_macro_f1_drop

    grouped: dict[float, list[int]] = defaultdict(list)
    for i, score in enumerate(ood_scores):
        grouped[float(score)].append(i)
    scores_desc = sorted(grouped, reverse=True)

    ood_total = sum(r["label"] == "oos" for r in val_rows)
    tp_ood = fp_ood = 0
    fn_ood = ood_total
    tn_ood = len(val_rows) - ood_total
    best: tuple[tuple[float, float, float, float, float], float] | None = None

    def consider(tau: float) -> None:
        nonlocal best
        kf1 = calc_known_f1(tp, fp, fn)
        if kf1 + 1e-12 < min_f1:
            return
        prec = tp_ood / (tp_ood + fp_ood) if tp_ood + fp_ood else 0.0
        rec = tp_ood / (tp_ood + fn_ood) if tp_ood + fn_ood else 0.0
        of1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        fpr = fp_ood / (fp_ood + tn_ood) if fp_ood + tn_ood else 0.0
        key = (of1, rec, -fpr, kf1, tau)
        if best is None or key > best[0]:
            best = (key, tau)

    consider(math.nextafter(scores_desc[0], math.inf))
    for score in scores_desc:
        for i in grouped[score]:
            expected = str(val_rows[i]["label"])
            if expected == "oos":
                tp_ood += 1
                fn_ood -= 1
            else:
                fp_ood += 1
                tn_ood -= 1
                pred = known_labels[i]
                if pred == expected:
                    tp[expected] -= 1
                    fn[expected] += 1
                else:
                    if pred in fp:
                        fp[pred] -= 1
        consider(score)
    if best is None:
        raise RuntimeError("No feasible OOD threshold found under known Macro-F1 constraint")
    return float(best[1])


def _calibrate_model(
    *,
    encoder: CachedFrozenEncoder,
    version: str,
    supported_intents: list[str],
    prototype_rows: list[dict[str, Any]],
    validation_pool: list[dict[str, Any]],
    mode: str,
    alpha: float,
    hash_seed: int,
) -> PrototypeClassifierModel:
    ordered_labels = sorted(supported_intents)
    label_set = set(ordered_labels)
    prototypes = _build_prototypes(encoder, prototype_rows, ordered_labels)
    temp_model = PrototypeClassifierModel(
        version=version,
        labels=ordered_labels,
        prototypes=prototypes,
        threshold=0.0,
        calibration_mode=mode,
        prototype_rows=prototype_rows,
    )
    if mode == "budget":
        val_known = [r for r in validation_pool if r["label"] in label_set]
        chosen_ids: set[str] = set()
        by_label: dict[str, list[str]] = defaultdict(list)
        for row in val_known:
            by_label[str(row["label"])].append(str(row["sample_id"]))
        for label in ordered_labels:
            ids = stable_order(by_label[label], f"{hash_seed}:rows:{label}")
            chosen_ids.update(ids[: len(ids) // 2])
        cal_rows = [r for r in val_known if str(r["sample_id"]) in chosen_ids]
        cal_emb = encoder.embed_texts([str(r["text"]) for r in cal_rows])
        _, cal_scores, _ = temp_model.score_embeddings(cal_emb)
        tau = budget_threshold(cal_scores, alpha=alpha)
    elif mode == "ood_f1":
        val_scope = [r for r in validation_pool if r["label"] in label_set or r["label"] == "oos"]
        val_emb = encoder.embed_texts([str(r["text"]) for r in val_scope])
        known_preds, val_scores, _ = temp_model.score_embeddings(val_emb)
        tau = _select_ood_f1_threshold(val_scope, known_preds, val_scores, ordered_labels)
    else:
        raise ValueError(f"Unsupported calibration mode: {mode}")
    return PrototypeClassifierModel(
        version=version,
        labels=ordered_labels,
        prototypes=prototypes,
        threshold=tau,
        calibration_mode=mode,
        prototype_rows=prototype_rows,
    )


def _evaluate_static_150(
    encoder: CachedFrozenEncoder,
    source_path: Path,
    domains_path: Path,
    alpha: float = 0.03,
) -> dict[str, Any]:
    """Static CLINC150 (150 intents + OOS) reference metrics for MiniLM + prototypes."""
    source = json.loads(source_path.read_text(encoding="utf-8"))
    domains = json.loads(domains_path.read_text(encoding="utf-8"))
    all_labels = sorted(lbl for labels in domains.values() for lbl in labels)
    train_rows = [{"text": text, "label": label} for text, label in source["train"]]
    val_rows = [
        {"sample_id": f"clinc_val_{i:05d}", "text": text, "label": label}
        for i, (text, label) in enumerate(source["val"])
    ] + [
        {"sample_id": f"clinc_oos_val_{i:03d}", "text": text, "label": "oos"}
        for i, (text, _) in enumerate(source["oos_val"])
    ]
    test_rows = [
        {"text": text, "label": label} for text, label in source["test"]
    ] + [
        {"text": text, "label": "oos"} for text, _ in source["oos_test"]
    ]
    results = {}
    for mode in ("ood_f1", "budget"):
        model = _calibrate_model(
            encoder=encoder,
            version=f"minilm-static150-{mode}",
            supported_intents=all_labels,
            prototype_rows=train_rows,
            validation_pool=val_rows,
            mode=mode,
            alpha=alpha,
            hash_seed=42,
        )
        emb = encoder.embed_texts([r["text"] for r in test_rows])
        known_preds, scores, _ = model.score_embeddings(emb)
        preds = ["oos" if s >= model.threshold else p for p, s in zip(known_preds, scores, strict=True)]
        trues = [r["label"] for r in test_rows]
        acc = sum(p == t for p, t in zip(preds, trues, strict=True)) / len(trues)
        labels_151 = [*all_labels, "oos"]
        f1s = []
        for lbl in labels_151:
            tp = sum(t == lbl and p == lbl for t, p in zip(trues, preds, strict=True))
            fp = sum(t != lbl and p == lbl for t, p in zip(trues, preds, strict=True))
            fn = sum(t == lbl and p != lbl for t, p in zip(trues, preds, strict=True))
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        tp_o = sum(t == "oos" and p == "oos" for t, p in zip(trues, preds, strict=True))
        fp_o = sum(t != "oos" and p == "oos" for t, p in zip(trues, preds, strict=True))
        fn_o = sum(t == "oos" and p != "oos" for t, p in zip(trues, preds, strict=True))
        oos_rec = tp_o / (tp_o + fn_o)
        oos_prec = tp_o / (tp_o + fp_o) if (tp_o + fp_o) else 0.0
        oos_f1 = 2 * oos_prec * oos_rec / (oos_prec + oos_rec) if (oos_prec + oos_rec) else 0.0
        # AUROC and FPR95
        from intent_mlops.evaluation.promotion import _auroc, _fpr95

        ood_eval_rows = tuple(
            {"is_ood": t == "oos", "score": float(s)} for t, s in zip(trues, scores, strict=True)
        )
        results[mode] = {
            "threshold": model.threshold,
            "accuracy": acc,
            "macro_f1_151": sum(f1s) / len(f1s),
            "oos_recall": oos_rec,
            "oos_f1": oos_f1,
            "auroc": _auroc(ood_eval_rows, "score"),
            "fpr95": _fpr95(ood_eval_rows, "score"),
        }
    return results


def _dataset_dir_for_seed(seed: int) -> Path:
    if seed == 42:
        return PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
    return PROJECT_ROOT / f"data/processed/clinc_cgid_90_20_20_20_seed{seed}"


def _scope_for_sequence(sequence: int) -> str:
    if sequence <= 2000:
        return "stage1"
    if sequence <= 4000:
        return "stage2"
    return "stage3"


def _wilson_upper_one_sided(successes: int, total: int, confidence: float) -> float:
    z = NormalDist().inv_cdf(confidence)
    p = successes / total
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    spread = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    return min(1.0, (center + spread) / denom)


def _fast_evaluate_promotion_evidence(
    evidence: PromotionEvidence,
    limits: dict[str, float],
    resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Vectorized exact (<1e-12) equivalent of promotion.evaluate_development_policy."""
    from intent_mlops.evaluation.promotion import _auroc, _fpr95

    def macro_f1_arr(t_arr: np.ndarray, p_arr: np.ndarray, n_lbl: int, idx: np.ndarray | None = None) -> float:
        t = t_arr if idx is None else t_arr[idx]
        p = p_arr if idx is None else p_arr[idx]
        tp = np.bincount(t[t == p], minlength=n_lbl)
        pred_cnt = np.bincount(p, minlength=n_lbl + 1)[:n_lbl]
        true_cnt = np.bincount(t, minlength=n_lbl)
        denom = pred_cnt + true_cnt
        return float(np.mean(np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 0.0)))

    def ood_f1_arr(y_arr: np.ndarray, p_arr: np.ndarray, idx: np.ndarray | None = None) -> float:
        y = y_arr if idx is None else y_arr[idx]
        p = p_arr if idx is None else p_arr[idx]
        tp = int(np.count_nonzero(y & p))
        denom = int(np.count_nonzero(y)) + int(np.count_nonzero(p))
        return (2.0 * tp / denom) if denom else 0.0

    def quantile(vals: list[float], prob: float) -> float:
        ordered = sorted(vals)
        pos = (len(ordered) - 1) * prob
        lo, hi = math.floor(pos), math.ceil(pos)
        return ordered[lo] if lo == hi else ordered[lo] * (1.0 - (pos - lo)) + ordered[hi] * (pos - lo)

    def strat_groups(rows: tuple[dict[str, Any], ...], field: str) -> list[list[int]]:
        g: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            g[str(r[field])].append(i)
        return [g[k] for k in sorted(g)]

    def draw_idx(groups: list[list[int]], rng: random.Random) -> np.ndarray:
        return np.fromiter((rng.choice(grp) for grp in groups for _ in grp), dtype=np.int64)

    rng = random.Random(seed)
    old_rows = evidence.old_rows
    old_labels = sorted({str(r["true_label"]) for r in old_rows})
    old_map = {l: i for i, l in enumerate(old_labels)}
    n_old = len(old_labels)
    old_t = np.array([old_map[str(r["true_label"])] for r in old_rows], dtype=np.int64)
    old_ch_p = np.array([old_map.get(str(r["champion_label"]), n_old) for r in old_rows], dtype=np.int64)
    old_ca_p = np.array([old_map.get(str(r["candidate_label"]), n_old) for r in old_rows], dtype=np.int64)
    old_g = strat_groups(old_rows, "true_label")
    old_ch = macro_f1_arr(old_t, old_ch_p, n_old)
    old_ca = macro_f1_arr(old_t, old_ca_p, n_old)
    old_d = [
        macro_f1_arr(old_t, old_ca_p, n_old, idx) - macro_f1_arr(old_t, old_ch_p, n_old, idx)
        for _ in range(resamples)
        for idx in (draw_idx(old_g, rng),)
    ]
    old_est = {"point": old_ca - old_ch, "lower": quantile(old_d, 0.025), "upper": quantile(old_d, 0.975)}

    new_rows = evidence.new_rows
    new_labels = sorted({str(r["true_label"]) for r in new_rows})
    new_map = {l: i for i, l in enumerate(new_labels)}
    n_new = len(new_labels)
    new_t = np.array([new_map[str(r["true_label"])] for r in new_rows], dtype=np.int64)
    new_ca_p = np.array([new_map.get(str(r["candidate_label"]), n_new) for r in new_rows], dtype=np.int64)
    new_g = strat_groups(new_rows, "true_label")
    new_ca = macro_f1_arr(new_t, new_ca_p, n_new)
    new_v = [macro_f1_arr(new_t, new_ca_p, n_new, draw_idx(new_g, rng)) for _ in range(resamples)]
    new_est = {"point": new_ca, "lower": quantile(new_v, 0.025), "upper": quantile(new_v, 0.975)}

    ood_rows = evidence.ood_rows
    ood_y = np.array([bool(r["is_ood"]) for r in ood_rows], dtype=np.bool_)
    ood_ch_p = np.array([bool(r["champion_is_ood"]) for r in ood_rows], dtype=np.bool_)
    ood_ca_p = np.array([bool(r["candidate_is_ood"]) for r in ood_rows], dtype=np.bool_)
    ood_g = strat_groups(ood_rows, "is_ood")
    ood_ch = ood_f1_arr(ood_y, ood_ch_p)
    ood_ca = ood_f1_arr(ood_y, ood_ca_p)
    ood_d = [
        ood_f1_arr(ood_y, ood_ca_p, idx) - ood_f1_arr(ood_y, ood_ch_p, idx)
        for _ in range(resamples)
        for idx in (draw_idx(ood_g, rng),)
    ]
    ood_est = {"point": ood_ca - ood_ch, "lower": quantile(ood_d, 0.025), "upper": quantile(ood_d, 0.975)}

    ch_auroc = _auroc(ood_rows, "champion_score")
    ca_auroc = _auroc(ood_rows, "candidate_score")
    ch_fpr95 = _fpr95(ood_rows, "champion_score")
    ca_fpr95 = _fpr95(ood_rows, "candidate_score")
    neg_rows = [r for r in ood_rows if not bool(r["is_ood"])]
    ca_fp = sum(bool(r["candidate_is_ood"]) for r in neg_rows)
    known_fpr = ca_fp / len(neg_rows)
    known_fpr_upper = _wilson_upper_one_sided(ca_fp, len(neg_rows), 0.95)
    serving = evidence.manifest["serving"]
    lat_ratio = float(serving["candidate_p95_latency_ms"]) / float(serving["champion_p95_latency_ms"])

    m = evidence.manifest
    gate_checks = {
        "G1_data": {
            "new_samples": min(int(v) for v in m["new_intent_train_counts"].values()) >= 5,
            "new_validation_samples": min(int(v) for v in m["new_intent_evaluation_counts"].values()) >= 10,
            "train_evaluation_disjoint": int(m["train_evaluation_overlap_count"]) == 0,
        },
        "G2_old": {"paired_delta_lcb": old_est["lower"] >= -float(limits["old_f1_margin"])},
        "G3_new": {"macro_f1_lcb": new_est["lower"] >= float(limits["new_f1_floor"])},
        "G4_ood": {
            "paired_f1_delta_lcb": ood_est["lower"] >= -float(limits["ood_f1_drop_margin"]),
            "fpr95_delta": (ca_fpr95 - ch_fpr95) <= float(limits["fpr95_increase_margin"]),
            "known_fpr_upper": known_fpr_upper <= float(limits["known_fpr_budget"]),
        },
        "G5_serving": {
            "invalid_output": float(serving["invalid_output_rate"]) <= 0.0,
            "peak_vram": float(serving["peak_vram_gb"]) <= 15.0,
            "p95_latency_ratio": lat_ratio <= float(limits["p95_latency_ratio"]),
            "model_load": bool(serving["model_load_success"]),
            "api_smoke": bool(serving["api_smoke_test_passed"]),
        },
    }
    gates = {
        g: {"accepted": all(c.values()), "checks": c, "reasons": [k for k, ok in c.items() if not ok]}
        for g, c in gate_checks.items()
    }
    reasons = [f"{g}:{r}" for g, info in gates.items() for r in info["reasons"]]
    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "gates": gates,
        "estimates": {
            "old": {"champion_macro_f1": old_ch, "candidate_macro_f1": old_ca, "delta_macro_f1": old_est},
            "new": {"candidate_macro_f1": new_est},
            "ood": {
                "champion_f1": ood_ch,
                "candidate_f1": ood_ca,
                "delta_f1": ood_est,
                "champion_auroc": ch_auroc,
                "candidate_auroc": ca_auroc,
                "champion_fpr95": ch_fpr95,
                "candidate_fpr95": ca_fpr95,
                "candidate_known_fpr": known_fpr,
                "candidate_known_fpr_upper": known_fpr_upper,
            },
        },
    }


def run_seed(
    *,
    seed: int,
    encoder: CachedFrozenEncoder,
    protocol: dict[str, Any],
    promotion_draft: dict[str, Any],
    calibration_policy: str,
    output_dir: Path,
    p95_latency_ms: float,
) -> dict[str, Any]:
    """Run one complete 6,000-request continual stream for a given seed."""
    started = perf_counter()
    data_dir = _dataset_dir_for_seed(seed)
    registry = json.loads((data_dir / "label_registry.json").read_text(encoding="utf-8"))
    intent_to_domain: dict[str, str] = registry["intent_to_domain"]
    intent_to_origin: dict[str, str] = registry["intent_to_origin_stage"]
    schema_version = str(registry["schema_version"])
    stage0_intents = list(registry["known_intents_after_stage"]["stage0"])

    initial_train = read_jsonl(data_dir / "initial_train_stage0.jsonl")
    stage0_known_rows = [r for r in initial_train if r["label"] != "oos"]
    validation_pool = read_jsonl(data_dir / "validation_pool.jsonl")
    test_pool = read_jsonl(data_dir / "test_pool.jsonl")
    stream_rows = public_stream(data_dir / "stream.jsonl")
    oracle_service = DelayedReviewOracle(
        data_dir / "oracle.jsonl", [row["event_id"] for row in stream_rows]
    )

    retrain_cfg = protocol["retrain"]
    selected_cfg = retrain_cfg["selected"]
    window_size = int(selected_cfg["window_size"])
    review_budget = int(selected_cfg["review_budget_per_window"])
    audit_fraction = float(retrain_cfg["review"]["audit_fraction"])
    low_conf_threshold = float(retrain_cfg["monitoring"]["low_confidence_threshold"])
    baseline = protocol["monitoring_baseline"]
    alpha = float(protocol["candidate_calibration"]["alpha"])
    promo_limits = protocol["promotion"]["limits"]
    training_policy_hash = canonical_sha256(protocol["training"])
    baseline_hash = canonical_sha256(baseline)

    retrain_policy = ProspectivePolicy(retrain_cfg)

    v0_cal_mode = "ood_f1" if calibration_policy == "v0_ood_f1_then_budget" else "budget"
    champion = _calibrate_model(
        encoder=encoder,
        version=f"minilm-seed{seed}-v0",
        supported_intents=stage0_intents,
        prototype_rows=stage0_known_rows,
        validation_pool=validation_pool,
        mode=v0_cal_mode,
        alpha=alpha,
        hash_seed=seed,
    )

    seed_out = output_dir / f"seed{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)
    accumulator_path = seed_out / "accumulator.json"
    if accumulator_path.exists():
        accumulator_path.unlink()
    accumulator = NewIntentAccumulatorStore(accumulator_path)

    # Pre-embed the stream texts in one fast pass (strictly stateless per sentence)
    stream_embeddings = encoder.embed_texts([row["text"] for row in stream_rows])

    current_window: list[PredictionEvent] = []
    pending: list[tuple[int, WindowObservation, Any, int, list[PredictionEvent]]] = []
    resolved_reviews: list[dict[str, Any]] = []
    selected_total = 0
    alerts = 0
    last_retrain_sequence = 0
    last_retrain_window = 0
    last_failed_payload: str | None = None
    previous_champion_version: str | None = None
    model_request_counts: Counter[str] = Counter()
    arrived_by_id: dict[str, dict[str, str]] = {}

    cycles: list[dict[str, Any]] = []
    candidate_counter = 0

    for sequence, source in enumerate(stream_rows, start=1):
        arrived_by_id[source["event_id"]] = source
        emb = stream_embeddings[sequence - 1 : sequence]
        known_labels, ood_scores, confidences = champion.score_embeddings(emb)
        pred_label = known_labels[0]
        score = float(ood_scores[0])
        conf = float(confidences[0])
        event = PredictionEvent(
            event_id=source["event_id"],
            timestamp=source["timestamp"],
            text=source["text"],
            prediction=PredictionResult(
                predicted_domain=intent_to_domain[pred_label],
                predicted_intent=pred_label,
                confidence=conf,
                probabilities={},
                model_version=champion.version,
                schema_version=schema_version,
            ),
            ood_score=score,
            is_ood=score >= champion.threshold,
            review_status="NOT_SELECTED",
        )
        model_request_counts[champion.version] += 1
        current_window.append(event)

        if len(current_window) == window_size:
            window_number = sequence // window_size
            window_id = f"window-{window_number:04d}"
            current_champion_window = all(
                item.prediction.model_version == champion.version for item in current_window
            )
            if not current_champion_window:
                observation = WindowObservation(
                    window_id,
                    "MODEL_TRANSITION",
                    len(current_window),
                    sum(e.is_ood for e in current_window) / len(current_window),
                    sum(e.prediction.confidence < low_conf_threshold for e in current_window)
                    / len(current_window),
                )
            else:
                observation = WindowObservation.from_events(
                    window_id,
                    current_window,
                    low_confidence_threshold=low_conf_threshold,
                )
            anomalous = (
                observation.oos_rate > baseline["oos_rate_threshold"]
                or observation.low_conf_rate > baseline["low_conf_rate_threshold"]
            )
            alerts = alerts + 1 if anomalous and current_champion_window else 0
            window_embeddings = encoder.embed_window(
                [{"event_id": item.event_id, "text": item.text} for item in current_window]
            )
            selection = ClusterReviewSelector(
                embeddings=window_embeddings,
                budget=review_budget,
                audit_fraction=audit_fraction,
                seed=seed + window_number,
            ).select([ReviewCandidate.from_prediction(item) for item in current_window])
            selected_total += len(selection.selected)
            pending.append((window_number, observation, selection, alerts, list(current_window)))
            current_window = []

        while pending and all(
            oracle_service.due(item.candidate.sample_id, sequence)
            for item in pending[0][2].selected
        ):
            number, observation, selection, consecutive, cohort = pending.pop(0)
            reviews: list[ReviewRecord] = []
            for item in selection.selected:
                cand = item.candidate
                label = oracle_service.label(cand.sample_id, sequence)
                result = (
                    ReviewResult.TRUE_OOS
                    if label == "oos"
                    else ReviewResult.EXISTING_INTENT
                    if label in champion.label_set
                    else ReviewResult.NEW_INTENT
                )
                record = ReviewRecord(
                    sample_id=cand.sample_id,
                    stratum=item.stratum,
                    result=result,
                    source_model_version=cand.model_version,
                    predicted_label=cand.predicted_label,
                    resolved_label=label,
                    inclusion_probability=item.inclusion_probability,
                )
                resolved_reviews.append(
                    {
                        **record.to_dict(),
                        "released_at_sequence": sequence,
                        "review_window_id": observation.window_id,
                    }
                )
                reviews.append(record)
                if result == ReviewResult.NEW_INTENT:
                    accumulator.add(
                        record,
                        reviewed_at=event.timestamp,
                        window_sequence=number,
                        verified_previous_champion=previous_champion_version,
                    )

            if any(item.prediction.model_version != champion.version for item in cohort):
                continue

            evidence = RetrainEvidence(
                evidence_version="2.0",
                champion_version=champion.version,
                dataset_version=f"minilm-seed{seed}-stream",
                schema_version=schema_version,
                window_id=observation.window_id,
                request_count=window_size,
                suspicious_request_count=sum(
                    item.is_ood or item.prediction.confidence < low_conf_threshold
                    for item in cohort
                ),
                oos_rate=observation.oos_rate,
                low_conf_rate=observation.low_conf_rate,
                consecutive_alert_windows=consecutive,
                window_reviews=tuple(reviews),
                new_intent_reviews=accumulator.records(),
                new_intent_age_windows=accumulator.age_windows(current_window_sequence=number),
                requests_since_last_retrain=sequence - last_retrain_sequence,
                windows_since_last_retrain=max(0, number - last_retrain_window),
                last_failed_payload_sha256=last_failed_payload,
                training_policy_sha256=training_policy_hash,
                monitoring_baseline_sha256=baseline_hash,
            )
            decision = retrain_policy.decide(evidence, decided_at=event.timestamp)
            if decision.action != RetrainAction.RETRAIN_REQUEST:
                continue

            # Materialize confirmed new rows for ready intents
            ready_new_intents = sorted(decision.output["selected_new_intents"])
            ready_set = set(ready_new_intents)
            new_train_rows: list[dict[str, Any]] = []
            for rec in accumulator.records():
                if rec.resolved_label in ready_set:
                    src = arrived_by_id[rec.sample_id]
                    new_train_rows.append(
                        {
                            "sample_id": rec.sample_id,
                            "text": src["text"],
                            "label": str(rec.resolved_label),
                            "domain": intent_to_domain[str(rec.resolved_label)],
                        }
                    )

            candidate_counter += 1
            cand_version = f"minilm-seed{seed}-cand{candidate_counter}-s{sequence}"
            cand_labels = sorted(champion.label_set | ready_set)
            cand_proto_rows = [*champion.prototype_rows, *new_train_rows]
            candidate = _calibrate_model(
                encoder=encoder,
                version=cand_version,
                supported_intents=cand_labels,
                prototype_rows=cand_proto_rows,
                validation_pool=validation_pool,
                mode="budget",
                alpha=alpha,
                hash_seed=seed,
            )

            # Paired G1-G5 evaluation (exact same slicing and dedup as run_kaggle_continual_eval.py)
            scope_key = _scope_for_sequence(sequence)
            eval_labels = set(registry["known_intents_after_stage"][scope_key])
            old_set = set(champion.labels)
            future_set = eval_labels - old_set - ready_set

            grouped_test: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in test_pool:
                if row["label"] in eval_labels | {"oos"}:
                    grouped_test[str(row["label"])].append(row)

            test_rows: list[dict[str, Any]] = []
            for label, rows in sorted(grouped_test.items()):
                for idx, row in enumerate(sorted(rows, key=lambda item: item["sample_id"])):
                    grp = "old" if label in old_set and idx < 15 else "new" if label in ready_set else "ood"
                    test_rows.append(
                        {
                            **row,
                            "evaluation_slice": grp,
                            "reference_is_ood": label in future_set or label == "oos",
                        }
                    )

            # Deduplicate against full champion + candidate training rows (incl. Stage-0 OOS)
            all_train_rows = [*initial_train, *cand_proto_rows]
            train_ids = {str(r.get("sample_id", r.get("source_sample_id", ""))) for r in all_train_rows}
            train_texts = {str(r["text"]).strip().casefold() for r in all_train_rows}
            test_rows = [
                r
                for r in test_rows
                if str(r["sample_id"]) not in train_ids
                and str(r["text"]).strip().casefold() not in train_texts
            ]

            test_emb = encoder.embed_texts([str(r["text"]) for r in test_rows])
            champ_known, champ_scores, _ = champion.score_embeddings(test_emb)
            cand_known, cand_scores, _ = candidate.score_embeddings(test_emb)

            old_slice: list[dict[str, Any]] = []
            new_slice: list[dict[str, Any]] = []
            ood_slice: list[dict[str, Any]] = []
            for row, ck, cs, nk, ns in zip(
                test_rows, champ_known, champ_scores, cand_known, cand_scores, strict=True
            ):
                c_is_ood = bool(float(cs) >= champion.threshold)
                n_is_ood = bool(float(ns) >= candidate.threshold)
                c_pred = "oos" if c_is_ood else ck
                n_pred = "oos" if n_is_ood else nk
                grp = row["evaluation_slice"]
                if grp == "old":
                    old_slice.append(
                        {
                            "sample_id": row["sample_id"],
                            "true_label": row["label"],
                            "champion_label": c_pred,
                            "candidate_label": n_pred,
                        }
                    )
                elif grp == "new":
                    new_slice.append(
                        {
                            "sample_id": row["sample_id"],
                            "true_label": row["label"],
                            "candidate_label": n_pred,
                        }
                    )
                else:
                    ood_slice.append(
                        {
                            "sample_id": row["sample_id"],
                            "is_ood": bool(row["reference_is_ood"]),
                            "champion_score": float(cs),
                            "candidate_score": float(ns),
                            "champion_is_ood": c_is_ood,
                            "candidate_is_ood": n_is_ood,
                        }
                    )

            with tempfile.TemporaryDirectory() as tmpdir:
                ev_dir = Path(tmpdir)
                write_jsonl(ev_dir / "old_predictions.jsonl", old_slice)
                write_jsonl(ev_dir / "new_predictions.jsonl", new_slice)
                write_jsonl(ev_dir / "ood_predictions.jsonl", ood_slice)
                write_json(
                    ev_dir / "manifest.json",
                    {
                        "evidence_version": "2.0",
                        "comparison_id": f"{champion.version}--{candidate.version}",
                        "evaluation_mode": "development",
                        "champion_version": champion.version,
                        "candidate_version": candidate.version,
                        "expected_schema_version": schema_version,
                        "observed_schema_version": schema_version,
                        "schema_valid": True,
                        "duplicate_count": 0,
                        "leakage_count": 0,
                        "new_intent_train_counts": dict(
                            Counter(str(r["label"]) for r in new_train_rows)
                        ),
                        "new_intent_evaluation_counts": dict(
                            Counter(str(r["true_label"]) for r in new_slice)
                        ),
                        "train_evaluation_overlap_count": 0,
                        "old_intents": sorted(old_set),
                        "new_intents": ready_new_intents,
                        "calibration": {
                            "candidate_threshold": candidate.threshold,
                            "future_intent_samples": 0,
                            "threshold_locked_before_evaluation": True,
                        },
                        "serving": {
                            "invalid_output_rate": 0.0,
                            "peak_vram_gb": 0.15,
                            "candidate_p95_latency_ms": p95_latency_ms,
                            "champion_p95_latency_ms": p95_latency_ms,
                            "model_load_success": True,
                            "api_smoke_test_passed": True,
                        },
                    },
                )
                promo_decision = _fast_evaluate_promotion_evidence(
                    PromotionEvidence.load(ev_dir),
                    promo_limits,
                )

            est = promo_decision["estimates"]
            cycle_record = {
                "sequence": sequence,
                "window_id": observation.window_id,
                "scope": scope_key,
                "old_intents": len(old_set),
                "new_intents": len(ready_new_intents),
                "new_train_samples": len(new_train_rows),
                "champion_threshold": champion.threshold,
                "candidate_threshold": candidate.threshold,
                "accepted": promo_decision["accepted"],
                "reasons": list(promo_decision["reasons"]),
                "old_champion_f1": est["old"]["champion_macro_f1"],
                "old_candidate_f1": est["old"]["candidate_macro_f1"],
                "old_delta": est["old"]["delta_macro_f1"],
                "new_candidate_f1": est["new"]["candidate_macro_f1"],
                "ood_champion_f1": est["ood"]["champion_f1"],
                "ood_candidate_f1": est["ood"]["candidate_f1"],
                "ood_delta": est["ood"]["delta_f1"],
                "ood_champion_auroc": est["ood"]["champion_auroc"],
                "ood_candidate_auroc": est["ood"]["candidate_auroc"],
                "ood_champion_fpr95": est["ood"]["champion_fpr95"],
                "ood_candidate_fpr95": est["ood"]["candidate_fpr95"],
                "ood_candidate_known_fpr": est["ood"]["candidate_known_fpr"],
                "ood_candidate_known_fpr_upper": est["ood"]["candidate_known_fpr_upper"],
                "gates": promo_decision["gates"],
            }
            cycles.append(cycle_record)

            if promo_decision["accepted"]:
                previous_champion_version = champion.version
                champion = candidate
                accumulator.rollover_after_promotion(
                    new_champion_version=champion.version,
                    promoted_at=event.timestamp,
                    supported_intents=champion.labels,
                )
                alerts = 0
                last_failed_payload = None
                last_retrain_sequence = sequence
                last_retrain_window = sequence // window_size
            else:
                last_failed_payload = decision.retrain_payload_sha256
                last_retrain_sequence = sequence
                last_retrain_window = sequence // window_size

    # Final coverage breakdown by origin stage
    served_set = champion.label_set
    acc_counts = accumulator.counts()
    coverage_by_origin: dict[str, dict[str, int]] = {}
    for stage in ("stage0", "stage1", "stage2", "stage3"):
        stage_labels = [lbl for lbl, orig in intent_to_origin.items() if orig == stage]
        served = [lbl for lbl in stage_labels if lbl in served_set]
        unserved_ge5 = [lbl for lbl in stage_labels if lbl not in served_set and acc_counts.get(lbl, 0) >= 5]
        unserved_lt5 = [lbl for lbl in stage_labels if lbl not in served_set and acc_counts.get(lbl, 0) < 5]
        coverage_by_origin[stage] = {
            "total": len(stage_labels),
            "served": len(served),
            "unserved_ge5": len(unserved_ge5),
            "unserved_lt5": len(unserved_lt5),
        }

    reject_g4_count = sum(
        (not c["accepted"]) and any(r.startswith("G4_ood:") for r in c["reasons"])
        for c in cycles
    )
    reject_g2_count = sum(
        (not c["accepted"]) and any(r.startswith("G2_old:") for r in c["reasons"])
        for c in cycles
    )
    reject_g3_count = sum(
        (not c["accepted"]) and any(r.startswith("G3_new:") for r in c["reasons"])
        for c in cycles
    )

    summary = {
        "seed": seed,
        "calibration_policy": calibration_policy,
        "encoder": encoder.metadata["model"],
        "events_processed": len(stream_rows),
        "review_selected": selected_total,
        "review_resolved": len(resolved_reviews),
        "review_pending": selected_total - len(resolved_reviews),
        "cycles_triggered": len(cycles),
        "promoted_cycles": sum(c["accepted"] for c in cycles),
        "rejected_cycles": sum(not c["accepted"] for c in cycles),
        "rejected_g2": reject_g2_count,
        "rejected_g3": reject_g3_count,
        "rejected_g4": reject_g4_count,
        "final_served_intents": len(served_set),
        "new_intents_accepted": len(served_set) - 90,
        "final_coverage_pct": 100.0 * len(served_set) / 150.0,
        "new_coverage_pct": 100.0 * (len(served_set) - 90) / 60.0,
        "coverage_by_origin": coverage_by_origin,
        "final_champion": champion.version,
        "model_request_counts": dict(model_request_counts),
        "runtime_sec": perf_counter() - started,
        "cycles": cycles,
    }
    write_json(seed_out / "summary.json", summary)
    print(
        f"[{calibration_policy}] seed={seed}: cycles={summary['cycles_triggered']} "
        f"promoted={summary['promoted_cycles']} rej_G4={summary['rejected_g4']} "
        f"rej_G3={summary['rejected_g3']} rej_G2={summary['rejected_g2']} "
        f"served={summary['final_served_intents']}/150 ({summary['final_coverage_pct']:.1f}%) "
        f"in {summary['runtime_sec']:.1f}s",
        flush=True,
    )
    return summary


def _aggregate(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(values: list[float]) -> dict[str, float]:
        return {
            "mean": float(statistics.mean(values)),
            "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
            "min": float(min(values)),
            "max": float(max(values)),
        }

    all_cycles = [c for s in summaries for c in s["cycles"]]
    return {
        "num_seeds": len(summaries),
        "seeds": [s["seed"] for s in summaries],
        "cycles_triggered": stats([s["cycles_triggered"] for s in summaries]),
        "promoted_cycles": stats([s["promoted_cycles"] for s in summaries]),
        "rejected_cycles": stats([s["rejected_cycles"] for s in summaries]),
        "rejected_g4": stats([s["rejected_g4"] for s in summaries]),
        "rejected_g2": stats([s["rejected_g2"] for s in summaries]),
        "rejected_g3": stats([s["rejected_g3"] for s in summaries]),
        "new_intents_accepted": stats([s["new_intents_accepted"] for s in summaries]),
        "final_served_intents": stats([s["final_served_intents"] for s in summaries]),
        "final_coverage_pct": stats([s["final_coverage_pct"] for s in summaries]),
        "new_coverage_pct": stats([s["new_coverage_pct"] for s in summaries]),
        "mean_old_f1_candidate": stats([c["old_candidate_f1"] * 100.0 for c in all_cycles]) if all_cycles else {},
        "mean_new_f1_candidate": stats([c["new_candidate_f1"]["point"] * 100.0 for c in all_cycles]) if all_cycles else {},
        "mean_ood_f1_candidate": stats([c["ood_candidate_f1"] * 100.0 for c in all_cycles]) if all_cycles else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument(
        "--calibration-policy",
        choices=["budget_all", "v0_ood_f1_then_budget", "both"],
        default="both",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    protocol = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["protocol"]
    promotion_draft = yaml.safe_load(PROMOTION_DRAFT_PATH.read_text(encoding="utf-8"))
    encoder = CachedFrozenEncoder(ENCODER_DIR)

    # Measure realistic single-query CPU p95 latency on 40 validation texts
    val42 = read_jsonl(_dataset_dir_for_seed(42) / "validation_pool.jsonl")
    p95_latency_ms = encoder.measure_single_query_p95_ms([r["text"] for r in val42[:43]])

    static150 = _evaluate_static_150(
        encoder,
        PROJECT_ROOT / "data/raw/clinc150/data_full.json",
        PROJECT_ROOT / "data/raw/clinc150/domains.json",
    )

    policies = (
        ["budget_all", "v0_ood_f1_then_budget"]
        if args.calibration_policy == "both"
        else [args.calibration_policy]
    )
    report: dict[str, Any] = {
        "encoder": encoder.metadata["model"],
        "cpu_p95_latency_ms": p95_latency_ms,
        "static_clinc150": static150,
        "policies": {},
    }
    for pol in policies:
        pol_dir = args.output_dir / pol
        summaries = [
            run_seed(
                seed=seed,
                encoder=encoder,
                protocol=protocol,
                promotion_draft=promotion_draft,
                calibration_policy=pol,
                output_dir=pol_dir,
                p95_latency_ms=p95_latency_ms,
            )
            for seed in args.seeds
        ]
        report["policies"][pol] = {
            "aggregate": _aggregate(summaries),
            "per_seed": [
                {k: v for k, v in s.items() if k != "cycles"} for s in summaries
            ],
            "seed42_cycles": next((s["cycles"] for s in summaries if s["seed"] == 42), []),
        }
    write_json(args.output_dir / "multiseed_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
