"""Align unordered GMM components to the named KMeans playstyle clusters."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def align_gmm_to_kmeans(kmeans_labels, gmm_labels, gmm_probabilities):
    """Match GMM components to KMeans clusters by maximum assignment overlap.

    Cluster IDs are arbitrary in both algorithms. The Hungarian assignment
    makes the probability columns and GMM labels use the KMeans taxonomy.
    """
    kmeans_labels = np.asarray(kmeans_labels, dtype=int)
    gmm_labels = np.asarray(gmm_labels, dtype=int)
    probabilities = np.asarray(gmm_probabilities, dtype=float)

    kmeans_ids = np.sort(np.unique(kmeans_labels))
    gmm_ids = np.arange(probabilities.shape[1], dtype=int)
    if len(kmeans_ids) != len(gmm_ids):
        raise ValueError("KMeans cluster count and GMM component count must match for alignment.")

    overlap = np.zeros((len(kmeans_ids), len(gmm_ids)), dtype=int)
    kmeans_index = {label: index for index, label in enumerate(kmeans_ids)}
    for kmeans_label, gmm_label in zip(kmeans_labels, gmm_labels):
        overlap[kmeans_index[kmeans_label], gmm_label] += 1

    row_indices, component_indices = linear_sum_assignment(-overlap)
    component_to_kmeans = {
        int(component_indices[i]): int(kmeans_ids[row_indices[i]])
        for i in range(len(row_indices))
    }

    aligned_labels = np.array(
        [component_to_kmeans[int(label)] for label in gmm_labels],
        dtype=int,
    )
    aligned_probabilities = np.zeros_like(probabilities)
    for component_id, kmeans_id in component_to_kmeans.items():
        aligned_probabilities[:, kmeans_id] = probabilities[:, component_id]

    agreement = float(np.mean(aligned_labels == kmeans_labels))
    return aligned_labels, aligned_probabilities, component_to_kmeans, agreement
