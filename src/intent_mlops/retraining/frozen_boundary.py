"""Train-only PCA and regularized diagonal intent boundaries for offline development.

This statistical probe is inspired by anisotropic boundaries, not an EliDecide
reproduction: no contrastive training, pseudo-open synthesis, or learned matrix.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA

from intent_mlops.retraining.frozen_detector import unit_matrix


@dataclass(frozen=True)
class DiagonalBoundary:
    labels: np.ndarray
    mean: np.ndarray
    components: np.ndarray
    centers: np.ndarray
    variances: np.ndarray
    pooled_variance: np.ndarray
    counts: np.ndarray
    explained_variance_ratio: np.ndarray

    def score(self, query):
        """Score only the nearest Euclidean centroid; never change generated labels.

        Equal centroid distances use the first label in the locked label order.
        Larger scores are more novel. Queries cannot update fitted statistics.
        """
        query = unit_matrix(query).astype(np.float64)
        if query.shape[1] != len(self.mean):
            raise ValueError("Query width differs from fitted boundary")
        projected = (query - self.mean) @ self.components.T
        residual = projected[:, None, :] - self.centers[None, :, :]
        squared = residual**2
        assigned = squared.sum(axis=2).argmin(axis=1)
        row = np.arange(len(query))
        scores = (squared[row, assigned] / self.variances[assigned]).mean(axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite boundary scores")
        return scores, assigned


def fit_boundary(
    reference,
    reference_labels,
    labels,
    *,
    n_components=32,
    prior_dof=32.0,
    variance_floor=1e-8,
    seed=42,
    pca_solver="randomized",
    pca_iterated_power=7,
    pca_n_oversamples=10,
    assignment="nearest_projected_euclidean_centroid",
    score="mean_squared_standardized_residual_of_assigned_centroid",
):
    """Fit from retained known training rows only; no query or audit arguments.

    v[c,j] = max((SS[c,j] + prior_dof * pooled[j]) /
                 (n[c] - 1 + prior_dof), variance_floor)
    pooled[j] = sum_c SS[c,j] / sum_c (n[c] - 1).
    Sparse classes therefore borrow within-class variance from the whole bank.
    PCA is centered, unwhitened, float64, with the original row frequencies.
    """
    reference = unit_matrix(reference).astype(np.float64)
    reference_labels = np.asarray(reference_labels)
    labels = np.asarray(labels)
    if (
        reference_labels.shape != (len(reference),)
        or labels.ndim != 1
        or len(labels) < 2
        or len(set(labels.tolist())) != len(labels)
        or any(not isinstance(label, str) or not label or label == "oos" for label in labels)
        or set(reference_labels.tolist()) != set(labels.tolist())
    ):
        raise ValueError("Require exactly the retained known labels and aligned references")
    if (
        type(n_components) is not int
        or not 1 <= n_components <= min(len(reference) - 1, reference.shape[1])
        or not np.isfinite(prior_dof)
        or prior_dof <= 0
        or not np.isfinite(variance_floor)
        or variance_floor <= 0
        or pca_solver != "randomized"
        or type(pca_iterated_power) is not int
        or pca_iterated_power < 0
        or type(pca_n_oversamples) is not int
        or pca_n_oversamples < 1
        or assignment != "nearest_projected_euclidean_centroid"
        or score != "mean_squared_standardized_residual_of_assigned_centroid"
    ):
        raise ValueError("Invalid boundary configuration")
    if len(reference) <= len(labels) or not np.any(reference != reference[0]):
        raise ValueError("Insufficient training variation to fit a boundary")
    pca = PCA(
        n_components=n_components,
        svd_solver=pca_solver,
        iterated_power=pca_iterated_power,
        n_oversamples=pca_n_oversamples,
        random_state=seed,
        whiten=False,
    ).fit(reference)
    # Use the same projection operation for reference rows and future queries.
    projected = (reference - pca.mean_) @ pca.components_.T
    centers, sums_of_squares, counts = [], [], []
    for label in labels:
        rows = projected[reference_labels == label]
        center = rows.mean(axis=0)
        centers.append(center)
        sums_of_squares.append(((rows - center) ** 2).sum(axis=0))
        counts.append(len(rows))
    counts = np.asarray(counts, dtype=np.int64)
    sums_of_squares = np.asarray(sums_of_squares)
    pooled = sums_of_squares.sum(axis=0) / (len(reference) - len(labels))
    variances = np.maximum(
        (sums_of_squares + prior_dof * pooled) / (counts[:, None] - 1 + prior_dof),
        variance_floor,
    )
    return DiagonalBoundary(
        labels=labels.copy(),
        mean=pca.mean_,
        components=pca.components_,
        centers=np.asarray(centers),
        variances=variances,
        pooled_variance=pooled,
        counts=counts,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
