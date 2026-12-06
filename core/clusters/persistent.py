"""Persistence-weighted clusters over K keyframes (GUIDELINE Phase 5, step 5.1).

Design: docs/design/persistent_clusters.md (open questions answered in ADR 0011).

Fixed by the guideline: K = 5 keyframes accumulated in one reference frame through odometry,
HDBSCAN(min_cluster_size=10, min_samples=5), persistence = appearance count / K, discard < 0.4.
Our choices (design doc / ADR 0011): appearance count = number of the K keyframes that contribute
at least one point to the cluster; clustering on XY (radar height is noisy), centroid in 3-D.
Poses come from odometry only: this module never sees reference trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass

import hdbscan
import numpy as np

K = 5
MIN_CLUSTER_SIZE, MIN_SAMPLES = 10, 5
MIN_PERSISTENCE = 0.4


@dataclass
class PersistentCluster:
    centroid: np.ndarray  # [3] in the reference frame of the poses
    persistence: float  # appearance count / K
    n_points: int
    members: np.ndarray  # [n_points] indices into np.concatenate(points_per_kf)


def persistent_clusters(
    points_per_kf: list[np.ndarray],
    poses: list[np.ndarray],
    min_persistence: float = MIN_PERSISTENCE,
) -> list[PersistentCluster]:
    """points_per_kf: K arrays [n_k, 5] (x, y, z, rrv, rcs) in each keyframe's own frame, n_k may be
    0. poses: K SE(3) [4, 4] mapping keyframe k into the common reference frame (odometry).
    -> clusters with persistence >= min_persistence, ordered by first member index."""
    k = len(points_per_kf)
    if k < 2 or len(poses) != k:
        raise ValueError(f"need >= 2 keyframes and one pose each, got {k} and {len(poses)}")
    if any(p.ndim != 2 or p.shape[1] != 5 for p in points_per_kf):
        raise ValueError("each keyframe must be [n, 5] (x, y, z, rrv, rcs)")
    xyz = np.concatenate(
        [
            p[:, :3] @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
            for p, T in zip(points_per_kf, poses)
        ]
    )
    kf = np.repeat(np.arange(k), [len(p) for p in points_per_kf])
    if len(xyz) < MIN_CLUSTER_SIZE:
        return []
    labels = hdbscan.HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES
    ).fit_predict(xyz[:, :2])
    out = []
    for lab in np.unique(labels[labels >= 0]):
        m = np.flatnonzero(labels == lab)
        count = len(np.unique(kf[m]))
        if count < min_persistence * k - 1e-9:  # exact for count / K at the 0.4 boundary
            continue
        out.append(PersistentCluster(xyz[m].mean(0), count / k, len(m), m))
    return sorted(out, key=lambda c: int(c.members[0]))
