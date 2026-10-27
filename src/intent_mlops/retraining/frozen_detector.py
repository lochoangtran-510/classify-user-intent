"""Exact train-reference novelty scores. Larger scores mean more novel."""

import numpy as np


def unit_matrix(values):
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not len(matrix) or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty finite embedding matrix")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(np.abs(norms - 1) > 2e-5):
        raise ValueError("Embeddings must be unit normalized")
    return matrix


def nearest(query, reference, k, *, self_reference=False, batch_size=128):
    """Cosine neighbors, stable by reference index for ties; diagonal excluded in fit."""
    query, reference = unit_matrix(query), unit_matrix(reference)
    if query.shape[1] != reference.shape[1] or not 1 <= k < len(reference):
        raise ValueError("Invalid neighbor count or embedding width")
    if batch_size < 1 or (self_reference and not np.array_equal(query, reference)):
        raise ValueError("Invalid batches or self-reference matrix")
    indices, distances = [], []
    for start in range(0, len(query), batch_size):
        matrix = 1 - np.clip(query[start : start + batch_size] @ reference.T, -1, 1)
        if self_reference:
            rows = np.arange(len(matrix))
            matrix[rows, start + rows] = np.inf
        order = np.argsort(matrix, axis=1, kind="stable")[:, :k]
        indices.append(order)
        distances.append(np.take_along_axis(matrix, order, axis=1))
    return np.concatenate(distances), np.concatenate(indices)


def novelty_scores(reference, query, *, k=5, density_floor=1e-6, batch_size=128):
    """Mean kNN distance and its ratio to neighbors' train-only mean kNN radii.

    This is a fixed density ratio, not LOF. Queries never update the reference
    distribution, and reference self-distances never enter the fitted radii.
    """
    if not np.isfinite(density_floor) or density_floor <= 0:
        raise ValueError("Density floor must be positive and finite")
    radii = nearest(reference, reference, k, self_reference=True, batch_size=batch_size)[0]
    radii = radii.mean(axis=1, dtype=np.float64)
    distances, indices = nearest(query, reference, k, batch_size=batch_size)
    raw = distances.mean(axis=1, dtype=np.float64)
    density = radii[indices].mean(axis=1)
    return {
        "knn_mean_cosine": raw,
        "knn_density_ratio": raw / np.maximum(density, density_floor),
    }
