"""Phase 3 multi-session helpers: frame-level poses under the three conditions (naive placement / fused / fused + vertical) built from the keyframe poses of ms_poses.py.

A keyframe condition pose Pc_k (x, y, yaw) and the odometry keyframe pose P0_k give the SE(2) correction G_k = Pc_k o P0_k^-1; G is interpolated in time to every radar frame and applied to the frame's
odometry pose (x, y, yaw); z gets the vertical correction C (fused only); roll and pitch stay as odometry estimated them.
"""

from __future__ import annotations

import numpy as np

from core.consensus.trajectory_pgo import compose, inverse

NAMES = ("loop1", "loop2", "loop3")


def load_cache(repo, name):
    z = np.load(repo / f"outputs/p5_snail/cache/ntu_{name}_oculii_ro.npz", allow_pickle=True)
    return {"R": z["R"], "p": z["p"], "t": z["t"]}


def frame_poses(cache, tk, P0, Pc, C=None):
    """-> (R [N, 3, 3], p [N, 3]) of every radar frame in the condition frame."""
    G = np.array([compose(Pc[k], inverse(P0[k])) for k in range(len(P0))])
    G[:, 2] = np.unwrap(G[:, 2])
    t = cache["t"]
    g = np.stack([np.interp(t, tk, G[:, c]) for c in range(3)], 1)
    c, s = np.cos(g[:, 2]), np.sin(g[:, 2])
    R, p = cache["R"].astype(np.float64), cache["p"].astype(np.float64)
    Rz = np.zeros((len(t), 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
    p2 = np.einsum("nij,nj->ni", Rz, p)
    p2[:, 0] += g[:, 0]
    p2[:, 1] += g[:, 1]
    if C is not None:
        p2[:, 2] = p[:, 2] + np.interp(t, tk, C)
    return Rz @ R, p2
