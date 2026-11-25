"""Radar frame preprocessing: height filter, DBSCAN labels, FPS to N points.

Design: docs/design/preprocess.md (revised by docs/decisions/0009). Paper: arXiv:2512.09608v2
§III-B1 ("we first employ DBSCAN to cluster raw points ... Then, we utilize farthest point
sampling (FPS) to unify two frames into the same number N") and §V-B1 (height filter, DBSCAN
parameters). FPS and short-frame padding follow upstream CAO-RONet `sample_points_fps`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import DBSCAN

from core.radar.preprocess_config import (
    DBSCAN_PARAMS,
    DEFAULT_TARGET_N,
    HEIGHT_RANGE_M,
    MIN_POINTS_AFTER_FILTER,
)


class InsufficientPointsError(ValueError):
    pass


class InsufficientClustersError(ValueError):
    pass


@dataclass
class PreprocessedFrame:
    points: torch.Tensor  # [N, 5] float32 (x, y, z, rrv, rcs), post-filter, post-FPS
    cluster_ids: torch.Tensor  # [N] int64 in [0, n_clusters - 1]; no -1
    n_clusters: int
    source_indices: torch.Tensor  # [N] int64 into the filtered+clustered set
    is_duplicate: torch.Tensor  # [N] bool: True for padding copies (frames with < N points)


@dataclass
class BatchedPreprocessedFrame:
    points: torch.Tensor  # [B, N, 5]
    cluster_ids: torch.Tensor  # [B, N]
    n_clusters: torch.Tensor  # [B] int64
    source_indices: torch.Tensor  # [B, N]
    is_duplicate: torch.Tensor  # [B, N]


def farthest_point_order(
    xyz: torch.Tensor, n_samples: int, rng: torch.Generator | None
) -> torch.Tensor:
    """FPS on 3-D coordinates: random first point, then repeatedly the farthest from the set.

    Same procedure as upstream CAO-RONet `farthest_point_sample`. n_samples <= len(xyz)."""
    n = xyz.shape[0]
    if not 1 <= n_samples <= n:
        raise ValueError(f"n_samples must be in [1, {n}], got {n_samples}")
    xyz = xyz.to(torch.float64)
    idx = torch.empty(n_samples, dtype=torch.int64)
    dist = torch.full((n,), float("inf"), dtype=torch.float64)
    far = int(torch.randint(0, n, (1,), generator=rng).item())
    for i in range(n_samples):
        idx[i] = far
        d = ((xyz - xyz[far]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = int(torch.argmax(dist).item())
    return idx


def _fps_indices(xyz: torch.Tensor, target_n: int, rng: torch.Generator | None):
    """-> (indices [target_n], is_duplicate [target_n]).

    n >= target_n: FPS to target_n. n < target_n: all points, then padding copies chosen in FPS
    order (upstream sample_points_fps). If the padding exceeds n, the FPS order is cycled; upstream
    would repeat index-0 duplicates there instead (documented deviation, preprocess.md)."""
    n = xyz.shape[0]
    if n >= target_n:
        return farthest_point_order(xyz, target_n, rng), torch.zeros(target_n, dtype=torch.bool)
    n_pad = target_n - n
    order = farthest_point_order(xyz, n, rng)
    pad = order[torch.arange(n_pad) % n]
    idx = torch.cat([torch.arange(n), pad])
    dup = torch.cat([torch.zeros(n, dtype=torch.bool), torch.ones(n_pad, dtype=torch.bool)])
    return idx, dup


def preprocess_radar_frame(
    points: torch.Tensor,
    dataset: str,
    target_n: int = DEFAULT_TARGET_N,
    rng: torch.Generator | None = None,
) -> PreprocessedFrame:
    """[M, 5] (x, y, z, rrv, rcs) in the canonical sensor frame -> PreprocessedFrame."""
    if dataset not in DBSCAN_PARAMS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {sorted(DBSCAN_PARAMS)}")
    if points.ndim != 2 or points.shape[1] != 5:
        raise ValueError(f"points must be [M, 5], got {tuple(points.shape)}")
    if target_n < 1:
        raise ValueError(f"target_n must be >= 1, got {target_n}")
    points = points.to(torch.float32)
    lo, hi = HEIGHT_RANGE_M
    points = points[(points[:, 2] >= lo) & (points[:, 2] <= hi)]
    if points.shape[0] < MIN_POINTS_AFTER_FILTER:
        raise InsufficientPointsError(
            f"{points.shape[0]} points after height filter (< {MIN_POINTS_AFTER_FILTER})"
        )
    eps, min_samples = DBSCAN_PARAMS[dataset]
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points[:, :2].cpu().numpy())
    keep = labels != -1
    _, dense = np.unique(labels[keep], return_inverse=True)
    n_clusters = int(dense.max()) + 1 if dense.size else 0
    if n_clusters < 2:
        raise InsufficientClustersError(f"DBSCAN found {n_clusters} cluster(s); need >= 2")
    points = points[torch.from_numpy(keep)]
    cluster_ids = torch.from_numpy(dense.astype(np.int64))
    idx, dup = _fps_indices(points[:, :3], target_n, rng)
    return PreprocessedFrame(
        points=points[idx].contiguous(),
        cluster_ids=cluster_ids[idx].contiguous(),
        n_clusters=n_clusters,
        source_indices=idx,
        is_duplicate=dup,
    )


def preprocess_batch(
    frames: list[torch.Tensor],
    dataset: str,
    target_n: int = DEFAULT_TARGET_N,
    rng: torch.Generator | None = None,
) -> BatchedPreprocessedFrame:
    out = [preprocess_radar_frame(f, dataset, target_n, rng) for f in frames]
    return BatchedPreprocessedFrame(
        points=torch.stack([o.points for o in out]),
        cluster_ids=torch.stack([o.cluster_ids for o in out]),
        n_clusters=torch.tensor([o.n_clusters for o in out], dtype=torch.int64),
        source_indices=torch.stack([o.source_indices for o in out]),
        is_duplicate=torch.stack([o.is_duplicate for o in out]),
    )
