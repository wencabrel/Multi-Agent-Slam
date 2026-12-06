"""Uncertainty propagation and information-form fusion (Phase 7 / contribution (4)); design: docs/design/cluster_fusion.md.

A map element is observed through a pose: its position error is the measurement error of the cluster centroid PLUS the pose error carried to the element.  For a planar pose with position
standard deviation s_p and heading standard deviation s_h, an element at lever arm l (vector from the pose to the element, xy) has the additional covariance
    s_p^2 I + s_h^2 (J l)(J l)^T ,   J = [[0, -1], [1, 0]]     (heading error moves the element across the lever arm)
`pose_sigma_from_anchors` gives (s_p, s_h) per keyframe as the odometry random walk since the nearest anchor (a keyframe constrained by an accepted cross-session / within-session edge).
`fuse_information` is the information-form weighted mean of Gaussians.
"""

from __future__ import annotations

import numpy as np

J = np.array([[0.0, -1.0], [1.0, 0.0]])


def pose_sigma_from_anchors(
    n_kf: int, anchors: np.ndarray, odo_sigma: tuple, anchor_sigma: tuple
) -> tuple:
    """odo_sigma = (m, rad) per keyframe step, anchor_sigma = (m, rad) of a constrained keyframe  ->  (s_p [n_kf], s_h [n_kf]).
    The random walk is counted from the nearest anchor on either side (the constraint pins the pose; the drift grows with the number of steps from it).
    """
    idx = np.arange(n_kf)
    steps = np.abs(idx[:, None] - np.asarray(anchors)[None]).min(1) if len(anchors) else idx
    return np.sqrt(anchor_sigma[0] ** 2 + odo_sigma[0] ** 2 * steps), np.sqrt(
        anchor_sigma[1] ** 2 + odo_sigma[1] ** 2 * steps
    )


def lever_arm_covariance(s_p: float, s_h: float, lever_xy: np.ndarray) -> np.ndarray:
    v = J @ lever_xy
    return s_p**2 * np.eye(2) + s_h**2 * np.outer(v, v)


def fuse_information(xs: list, covs: list):
    """information-form fusion of Gaussians (x_i, S_i): returns (x, S) with S^-1 = sum S_i^-1, x = S sum S_i^-1 x_i"""
    L = [np.linalg.inv(c) for c in covs]
    S = np.linalg.inv(sum(L))
    return S @ sum(li @ x for li, x in zip(L, xs)), S
