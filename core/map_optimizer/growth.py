"""Design: docs/design/map_optimizer.md

Phase 3 growth: depth-assisted ground completion (Super4DR Sec. IV-B1).  Virtual ground points = road-mask pixels x metric depth (radar-anchored scale), brought to the world with the camera pose; the
virtual ground plane is aligned to the ground plane fitted to the radar points on the road (Rodrigues rotation + translation along the normal, paper Eq. 24-25), which removes the near-field height
bias of the depth network (measured on NTU cp: ground 0.36 m too low at 0-8 m, 0.16 m at 8-15 m, +0.05 m at 15-30 m, before alignment).
"""

from __future__ import annotations

import numpy as np


def fit_plane_ransac(
    P: np.ndarray,
    iters: int = 200,
    tol: float = 0.15,
    up=(0.0, 0.0, 1.0),
    max_tilt_deg: float = 25.0,
    rng=None,
):
    """plane n . p + d = 0 (n unit, pointing up) from an iterative RANSAC with a normal prior: hypotheses whose normal tilts more than max_tilt_deg from `up` are rejected (the paper removes
    nearby outliers and refits until the normal is vertical; the tilt gate does the same in one pass), refit by least squares on the inliers.  None if no valid plane.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    up = np.asarray(up, float)
    if len(P) < 30:
        return None
    best, best_in = None, 0
    cos_max = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n @ up < 0:
            n = -n
        if n @ up < cos_max:
            continue
        d = -n @ s[0]
        k = int((np.abs(P @ n + d) < tol).sum())
        if k > best_in:
            best, best_in = (n, d), k
    if best is None or best_in < 20:
        return None
    n, d = best
    inl = P[np.abs(P @ n + d) < tol]
    c = inl.mean(0)
    n2 = np.linalg.svd(inl - c)[2][-1]
    n2 = n2 if n2 @ up > 0 else -n2
    return n2, -n2 @ c


def rodrigues(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """rotation taking unit vector a onto unit vector b (paper Eq. 24-25)."""
    v = np.cross(a, b)
    s2 = v @ v
    if s2 < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - a @ b) / s2)


def align_ground(
    virtual: np.ndarray,
    plane_virtual,
    plane_radar,
    max_shift: float = 1.0,
    max_tilt_deg: float = 10.0,
):
    """move the virtual ground points so that their plane coincides with the radar ground plane: rotate the normal onto the radar normal about the virtual plane's foot point nearest the points'
    centroid, then translate along the normal.  The correction is bounded (max_shift m, max_tilt_deg) - a wrong radar plane must not move the ground far.  -> aligned points, (tilt deg, shift m).
    """
    na, da = plane_virtual
    nb, db = plane_radar
    R = rodrigues(na, nb)
    tilt = np.degrees(np.arccos(np.clip(na @ nb, -1, 1)))
    c = virtual.mean(0)
    Q = (virtual - c) @ R.T + c
    shift = -(
        nb @ Q.mean(0) + db
    )  # distance from the rotated cloud's centroid to the radar plane, along the radar normal
    if abs(shift) > max_shift or tilt > max_tilt_deg:
        return virtual, (tilt, 0.0)
    return Q + shift * nb, (tilt, shift)
