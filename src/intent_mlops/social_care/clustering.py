from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FASTEMBED_CACHE = PROJECT_ROOT / "runtime" / "review-embeddings" / "model-cache"
DEFAULT_FASTEMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_EMBEDDER_CACHE: dict[tuple[str, str], Any] = {}

_SUGGESTED_LABEL_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("hotel", "resort", "room", "accommodation", "stay", "booking.com"), "book_hotel"),
    (("exchange rate", "currency", "convert", "usd", "vnd", "yen", "euro"), "exchange_rate"),
    (
        (
            "international fee",
            "international transaction",
            "foreign transaction",
            "overseas fee",
            "fx fee",
            "international",
            "abroad",
            "another country",
            "outside the country",
            "foreign country",
        ),
        "international_fees",
    ),
    (("transfer", "wire", "send money", "remittance"), "transfer"),
    (("account blocked", "account is blocked", "locked out", "cannot log in"), "account_blocked"),
    (("confirm my reservation", "confirm reservation", "confirm booking"), "confirm_reservation"),
    (("bitcoin", "crypto", "airdrop", "token", "coin", "nft"), "crypto_spam"),
    (("bill due", "due date", "when is my bill"), "bill_due"),
    (("credit limit", "increase my limit", "raise my limit"), "credit_limit_change"),
    (("calorie", "calories", "how many cal"), "calories"),
    (("timezone", "time zone", "what time is it in"), "timezone"),
)


def _suggest_label(texts: list[str]) -> str:
    combined = " ".join(texts).lower()
    best_label = "new_intent_candidate"
    best_hits = 0
    for keywords, label in _SUGGESTED_LABEL_PATTERNS:
        hits = sum(1 for kw in keywords if kw in combined)
        if hits > best_hits:
            best_hits = hits
            best_label = label
    return best_label


def _load_fastembed_model(cache_dir: Path, model_name: str) -> Any | None:
    if not cache_dir.is_dir():
        return None
    if not any(cache_dir.iterdir()):
        return None
    cache_key = (str(cache_dir.resolve()), model_name)
    if cache_key in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[cache_key]
    try:
        from fastembed import TextEmbedding

        model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir),
            threads=2,
            providers=["CPUExecutionProvider"],
            local_files_only=True,
        )
        _EMBEDDER_CACHE[cache_key] = model
        return model
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


class OODClusterer:
    """Semantic clustering for blocked OOD comments (fastembed local cache or sklearn TF-IDF)."""

    def __init__(
        self,
        *,
        cache_dir: Path = DEFAULT_FASTEMBED_CACHE,
        model_name: str = DEFAULT_FASTEMBED_MODEL,
        prefer_fastembed: bool = True,
        distance_threshold: float | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.model_name = model_name
        self._fastembed = (
            _load_fastembed_model(self.cache_dir, model_name) if prefer_fastembed else None
        )
        self.backend = "fastembed_local" if self._fastembed is not None else "sklearn_tfidf"
        if distance_threshold is not None:
            self.distance_threshold = float(distance_threshold)
        else:
            self.distance_threshold = 0.62 if self._fastembed is not None else 0.80

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self._fastembed is not None:
            vectors = np.asarray(list(self._fastembed.embed(texts, batch_size=32)), dtype=np.float32)
            return normalize(vectors)

        cleaned = [re.sub(r"\s+", " ", t.strip().lower()) or "empty" for t in texts]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        matrix = vectorizer.fit_transform(cleaned).toarray().astype(np.float32)
        return normalize(matrix)

    def cluster_items(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return []

        texts = [
            str(item.get("normalized_en_text") or item.get("original_text") or "").strip()
            for item in items
        ]
        embeddings = self._embed(texts)

        if len(items) == 1:
            labels = [0]
        else:
            clustering = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=self.distance_threshold,
            )
            labels = clustering.fit_predict(embeddings).tolist()

        grouped_indices: dict[int, list[int]] = {}
        for idx, cluster_label in enumerate(labels):
            grouped_indices.setdefault(int(cluster_label), []).append(idx)

        clusters: list[dict[str, Any]] = []
        for indices in grouped_indices.values():
            cluster_items = [items[i] for i in indices]
            cluster_texts = [texts[i] for i in indices]
            cluster_vecs = embeddings[indices]
            centroid = cluster_vecs.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0:
                centroid = centroid / norm
            sims = cluster_vecs @ centroid
            ranked_local = sorted(
                range(len(indices)),
                key=lambda pos: float(sims[pos]),
                reverse=True,
            )
            representative_texts = [cluster_texts[pos] for pos in ranked_local[:3]]
            representative_originals = [
                str(cluster_items[pos].get("original_text", cluster_texts[pos]))
                for pos in ranked_local[:3]
            ]

            review_ids = sorted(str(item["review_id"]) for item in cluster_items)
            cluster_hash = hashlib.sha1("|".join(review_ids).encode("utf-8")).hexdigest()[:8]
            cluster_id = f"cluster-{cluster_hash}"

            pending_count = sum(
                1 for item in cluster_items if item.get("review_status") == "PENDING"
            )
            confirmed_count = sum(
                1 for item in cluster_items if item.get("review_status") == "CONFIRMED"
            )
            confirmed_labels = sorted(
                {
                    str(item["confirmed_label"])
                    for item in cluster_items
                    if item.get("confirmed_label")
                }
            )
            avg_ood = float(
                sum(float(item.get("ood_score", 0.0)) for item in cluster_items)
                / len(cluster_items)
            )
            clusters.append(
                {
                    "cluster_id": cluster_id,
                    "size": len(cluster_items),
                    "backend": self.backend,
                    "suggested_label": (
                        confirmed_labels[0] if confirmed_labels else _suggest_label(cluster_texts)
                    ),
                    "avg_ood_score": round(avg_ood, 4),
                    "pending_count": pending_count,
                    "confirmed_count": confirmed_count,
                    "representative_texts": representative_texts,
                    "representative_originals": representative_originals,
                    "review_ids": review_ids,
                    "items": cluster_items,
                }
            )

        clusters.sort(key=lambda c: (-int(c["size"]), c["cluster_id"]))
        return clusters
