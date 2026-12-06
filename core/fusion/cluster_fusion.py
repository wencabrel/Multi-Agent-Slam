"""Cluster-level fusion (Phase 7 / contribution (2)); design: docs/design/cluster_fusion.md.

Matched clusters (core.fusion.cluster_matching.match_clusters) are replaced by the information-weighted mean of their centroids; every member point of a matched cluster is moved by the shift of its cluster
centroid.  Unmatched clusters pass through unchanged.  weights = 'fim' (each cluster's covariance), 'uniform' (equal weights, the ablation of the FIM)."""

from __future__ import annotations

import numpy as np

from core.uncertainty.propagation import fuse_information


def fused_shifts(
    xy_a: np.ndarray,
    cov_a: np.ndarray,
    xy_b: np.ndarray,
    cov_b: np.ndarray,
    matches: np.ndarray,
    weights: str = "fim",
):
    """-> shift_a [Na, 2], shift_b [Nb, 2]: the displacement of each cluster centroid to the fused centroid (zero when unmatched)"""
    sa, sb = np.zeros_like(xy_a), np.zeros_like(xy_b)
    for i, j in matches:
        ca, cb = (cov_a[i], cov_b[j]) if weights == "fim" else (np.eye(2), np.eye(2))
        x, _ = fuse_information([xy_a[i], xy_b[j]], [ca, cb])
        sa[i], sb[j] = x - xy_a[i], x - xy_b[j]
    return sa, sb
