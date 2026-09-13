"""Window-local semantic diversity sampling; no cluster label propagation."""

from __future__ import annotations

import math

from intent_mlops.retraining.evidence import ReviewStratum
from intent_mlops.retraining.review_selection import (
    ReviewSelection,
    SelectedReview,
    StratifiedReviewSelector,
)


class ClusterReviewSelector(StratifiedReviewSelector):
    """Identical random audit, then KMeans representatives in a high-OOD pool.

    Cluster count is derived from annotation budget, never from hidden intent counts.
    Only embeddings of candidates in the current window are accessed.
    """

    def __init__(self, *, embeddings, **kwargs):
        super().__init__(**kwargs)
        self.embeddings = embeddings

    def select(self, candidates):
        import numpy as np
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits

        baseline = super().select(candidates)
        audit = [r for r in baseline.selected if r.stratum == ReviewStratum.RANDOM_AUDIT]
        budget = baseline.discovery_count
        if not budget:
            return baseline
        audit_ids = {r.candidate.sample_id for r in audit}
        pool = sorted(
            (c for c in candidates if c.sample_id not in audit_ids),
            key=lambda c: (-c.ood_score, c.confidence, c.sample_id),
        )[: 3 * budget]
        vectors = np.asarray([self.embeddings[c.sample_id] for c in pool], dtype=np.float32)
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Cluster embeddings must be a finite matrix")
        norms = np.linalg.norm(vectors, axis=1)
        if (norms <= 0).any():
            raise ValueError("Cluster embeddings must be nonzero")
        vectors = vectors / norms[:, None]
        k = min(math.ceil(budget / 3), len(np.unique(vectors, axis=0)))
        with threadpool_limits(limits=1):
            model = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(vectors)
        groups = []
        for label in sorted(set(model.labels_)):
            members = np.flatnonzero(model.labels_ == label).tolist()
            center = min(
                members,
                key=lambda i: (
                    float(np.linalg.norm(vectors[i] - model.cluster_centers_[label])),
                    pool[i].sample_id,
                ),
            )
            # Center first, then high-OOD members. Round-robin prevents a large
            # cluster consuming the entire budget. Every chosen row needs review.
            groups.append([center] + [i for i in members if i != center])
        groups.sort(key=lambda g: min(g))  # clusters prioritized by best OOD rank
        selected = []
        while len(selected) < budget:
            for group in groups:
                if group and len(selected) < budget:
                    selected.append(group.pop(0))
        discovery = [SelectedReview(pool[i], ReviewStratum.DISCOVERY, None) for i in selected]
        return ReviewSelection(
            tuple(discovery + audit),
            baseline.population_size,
            self.budget,
            len(discovery),
            len(audit),
        )
