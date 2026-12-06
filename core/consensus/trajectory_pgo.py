"""Multi-session SE(2) pose-graph optimisation (Phase 6 centralised reference of the consensus).

Design: docs/design/trajectory_pgo.md

Poses are (x, y, yaw) per keyframe.  Edges: (i, j, z, sigma) with z = pose j in the frame of pose i, sigma = (trans m, rot rad).  Huber loss.  The
first pose of the first session is held fixed; other sessions are free, so the inter-session edges also solve the offset between their odometry frames.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def relative(pi: np.ndarray, pj: np.ndarray) -> np.ndarray:
    """pose j in the frame of pose i; poses [3] = (x, y, yaw)."""
    c, s = np.cos(pi[2]), np.sin(pi[2])
    d = pj[:2] - pi[:2]
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], wrap(pj[2] - pi[2])])


def optimise(
    poses: np.ndarray,
    edges: list,
    fixed: int = 0,
    schedule: tuple = (30.0, 10.0, 3.0),
    max_nfev: int = 100,
) -> np.ndarray:
    """poses [N, 3] initial; edges [(i, j, z[3], sigma_t, sigma_r)] -> optimised poses [N, 3].

    Huber loss in units of sigma, solved with a decreasing scale (graduated): a flat 1-sigma Huber stalls when the sessions start several sigma apart
    (measured: constraint residual 7.4 m -> 6.4 m), a wide scale first lets the graph move, a narrow one last keeps gross outliers linear.
    """
    n = len(poses)
    free = np.array([k for k in range(n) if k != fixed])
    idx = -np.ones(n, int)
    idx[free] = np.arange(len(free))

    def full(x):
        P = poses.copy()
        P[free] = x.reshape(-1, 3)
        return P

    def residual(x):
        P = full(x)
        out = np.empty(3 * len(edges))
        for e, (i, j, z, st, sr) in enumerate(edges):
            r = relative(P[i], P[j]) - z
            out[3 * e : 3 * e + 3] = [r[0] / st, r[1] / st, wrap(r[2]) / sr]
        return out

    S = lil_matrix((3 * len(edges), 3 * len(free)), dtype=int)
    for e, (i, j, *_r) in enumerate(edges):
        for k in (i, j):
            if idx[k] >= 0:
                S[3 * e : 3 * e + 3, 3 * idx[k] : 3 * idx[k] + 3] = 1
    x = poses[free].ravel()
    for scale in schedule:
        x = least_squares(
            residual,
            x,
            jac_sparsity=S,
            loss="huber",
            f_scale=scale,
            max_nfev=max_nfev,
            x_scale="jac",
        ).x
    return full(x)


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """pose of b (given in the frame of a) in a's parent frame."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def align_session(poses: np.ndarray, rows: slice, i: int, j: int, z: np.ndarray) -> np.ndarray:
    """Move the poses in `rows` (one session, its own odometry frame) rigidly so that pose j (inside rows) lands where the inter-session edge
    (i, j, z) says: pose_j = pose_i composed with z.  Gives the robust solver a start inside its basin.
    """
    P = poses.copy()
    target = compose(P[i], z)
    dth = wrap(target[2] - P[j][2])
    c, s = np.cos(dth), np.sin(dth)
    R = np.array([[c, -s], [s, c]])
    t = target[:2] - R @ P[j][:2]
    P[rows, :2] = P[rows, :2] @ R.T + t
    P[rows, 2] = wrap(P[rows, 2] + dth)
    return P


def inverse(z: np.ndarray) -> np.ndarray:
    """inverse of a relative pose (x, y, yaw)."""
    c, s = np.cos(z[2]), np.sin(z[2])
    return np.array([-(c * z[0] + s * z[1]), -(-s * z[0] + c * z[1]), -z[2]])
