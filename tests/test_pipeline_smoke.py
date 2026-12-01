"""Smoke test of the multi-session pipeline: 2 sessions x 50 keyframes on a synthetic world with known truth, CPU only.  Design: docs/design/cluster_fusion.md

Two sessions drive the same 500 m path with independent odometry drift (yaw bias + noise) and different odometry frames.  Nodes exchange real wire messages, verify by geometry,
answer with EDGE messages; the consolidation fuses.  Checks: edges are found and correct against the truth, the fused trajectories beat the odometry, the bytes are as packed.
"""

import time

import numpy as np

from core.comm.payload import unpack_edge
from core.pipeline.session_node import SessionNode, carry, fuse_sessions

N, STEP_M = 50, 10.0


def _world(seed=0):
    r = np.random.default_rng(seed)
    s = np.arange(N) * STEP_M
    path = np.stack([s, 25 * np.sin(s / 120.0)], 1)
    yaw = np.arctan2(np.gradient(path[:, 1]), np.gradient(path[:, 0]))
    land = np.c_[r.uniform(-30, 560, 1500), r.uniform(-90, 90, 1500)]
    return path, yaw, land


def _session(path, yaw, land, seed, offset, off_yaw, yaw_bias_deg):
    r = np.random.default_rng(seed)
    n = len(path)
    xy_sets = []
    for i in range(n):
        d = land - path[i]
        c, s = np.cos(yaw[i]), np.sin(yaw[i])
        loc = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)
        loc = loc[np.hypot(loc[:, 0], loc[:, 1]) < 70]
        xy_sets.append(loc + r.normal(0, 0.3, loc.shape))
    # odometry: true relative motion + yaw bias + noise, in a displaced frame
    pose = [np.array([*offset, off_yaw])]
    for i in range(n - 1):
        c, s = np.cos(yaw[i]), np.sin(yaw[i])
        d = path[i + 1] - path[i]
        rel = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], yaw[i + 1] - yaw[i]]) + np.array([0.05, 0.0, np.radians(yaw_bias_deg)]) + r.normal(0, [0.1, 0.1, np.radians(0.15)])
        p = pose[-1]
        cp, sp = np.cos(p[2]), np.sin(p[2])
        pose.append(np.array([p[0] + cp * rel[0] - sp * rel[1], p[1] + sp * rel[0] + cp * rel[1], p[2] + rel[2]]))
    return np.array(pose), xy_sets


def _ate(est_xy, true_xy):
    me, mt = est_xy.mean(0), true_xy.mean(0)
    U, _, Vt = np.linalg.svd((est_xy - me).T @ (true_xy - mt))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return float(np.sqrt(np.mean(np.sum((est_xy @ R.T + (mt - R @ me) - true_xy) ** 2, axis=1))))


def test_two_sessions_fuse_end_to_end():
    t0 = time.time()
    path, yaw, land = _world()
    # independent yaw biases: a drift common to both sessions would be consistent between them and invisible to cross-session edges
    pa, xa = _session(path, yaw, land, 1, (0.0, 0.0), 0.0, +0.6)
    pb, xb = _session(path, yaw, land, 2, (80.0, -40.0), 0.4, -0.5)
    # the world has only 50 keyframes, so the shortlist is smaller and the acceptance thresholds are relaxed here (defaults: 30 candidates, contrast 3, agreement 4)
    kw = dict(budget=96, k_cand=12, contrast_min=2.0, agree_min=2)
    A, B = SessionNode(0, pa, xa, **kw), SessionNode(1, pb, xb, **kw)
    ma, mb = [A.broadcast(i) for i in range(N)], [B.broadcast(i) for i in range(N)]
    assert all(len(m) == 8 + 12 + 20 + 4 * 96 for m in ma)                         # header + pose + ring + positions, as packed
    for m in mb:
        A.ingest(m)
    for m in ma:
        B.ingest(m)
    edges = []
    for i in range(5, N, 5):                                                       # B answers A's queries and the reverse
        e, _ = B.answer(0, i)
        edges += [e] if e else []
        e, _ = A.answer(1, i)
        edges += [e] if e else []
    assert len(edges) >= 6
    # the accepted edges agree with the truth: same path, so A's keyframe q and B's keyframe k are the same place when k ~ q
    ok = 0
    for e in edges:
        o, k, t, kq, z = unpack_edge(e)
        ok += abs(k - kq) <= 2
    assert ok >= 0.8 * len(edges)
    F, keep = fuse_sessions([pa, pb], edges, spacing=5)                            # 29 deg of accumulated yaw drift over 50 keyframes needs knots every 5 here (measured: 50 or 10 reject genuine edges)
    true = path
    before = [_ate(pa[:, :2], true), _ate(pb[:, :2], true)]
    after = [_ate(F[0][:, :2], true), _ate(F[1][:, :2], true)]
    assert np.mean(after) < 0.5 * np.mean(before), (before, after)
    assert time.time() - t0 < 300                                                  # guideline: < 5 min on CPU
