"""Design: docs/design/persistent_clusters.md.  Per-frame DBSCAN clusters (the ablation (a) alternative to persistent clusters): a single frame's static points, DBSCAN on xy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import DBSCAN

EPS_M, MIN_SAMPLES = 1.0, 5


@dataclass
class FrameCluster:
    centroid: np.ndarray       # [3]
    persistence: float         # a single frame: 1.0
    n_points: int
    members: np.ndarray        # indices into the frame's point array


def frame_clusters(xyz: np.ndarray, eps: float = EPS_M, min_samples: int = MIN_SAMPLES) -> list[FrameCluster]:
    if len(xyz) < min_samples:
        return []
    lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(xyz[:, :2])
    out = []
    for l in np.unique(lab[lab >= 0]):
        m = np.flatnonzero(lab == l)
        out.append(FrameCluster(xyz[m].mean(0), 1.0, len(m), m))
    return out
