"""Tests of core.consensus.trajectory_pgo (synthetic).  Design: docs/design/trajectory_pgo.md"""

import numpy as np

from core.consensus.trajectory_pgo import align_session, optimise, relative


def _chain(n, seed=0):
    r = np.random.default_rng(seed)
    P = [np.zeros(3)]
    for _ in range(n - 1):
        th = P[-1][2] + 0.05 + r.normal(0, 0.01)
        P.append(
            P[-1] + np.array([np.cos(th), np.sin(th), 0]) * 5 + np.array([0, 0, th - P[-1][2]])
        )
    return np.array(P)


def test_loop_closure_removes_drift():
    gt = _chain(60)
    r = np.random.default_rng(1)
    edges, est = [], [gt[0]]
    for k in range(59):
        z = (
            relative(gt[k], gt[k + 1])
            + np.array([0.05, 0.05, 0.01]) * r.normal(size=3)
            + np.array([0.1, 0, 0.003])
        )  # biased odometry
        edges.append((k, k + 1, z, 0.3, 0.02))
        c, s = np.cos(est[-1][2]), np.sin(est[-1][2])
        est.append(est[-1] + np.array([c * z[0] - s * z[1], s * z[0] + c * z[1], z[2]]))
    est = np.array(est)
    edges.append((0, 59, relative(gt[0], gt[59]), 0.2, 0.01))
    out = optimise(est, edges)
    assert (
        np.linalg.norm(out[-1, :2] - gt[-1, :2])
        < 0.2 * np.linalg.norm(est[-1, :2] - gt[-1, :2]) + 0.3
    )


def test_free_second_session_is_aligned_by_an_inter_session_edge():
    gt = _chain(20)
    c, s_ = np.cos(0.3), np.sin(0.3)
    moved = np.array(
        [[c * p[0] - s_ * p[1] + 100.0, s_ * p[0] + c * p[1] - 50.0, p[2] + 0.3] for p in gt]
    )  # the same path in a rigidly displaced odometry frame
    est = np.vstack([gt, moved])
    edges = [(k, k + 1, relative(gt[k], gt[k + 1]), 0.1, 0.01) for k in range(19)]
    edges += [(20 + k, 21 + k, relative(gt[k], gt[k + 1]), 0.1, 0.01) for k in range(19)]
    edges.append((5, 25, np.zeros(3), 0.1, 0.01))  # the same place seen by both sessions
    est = align_session(
        est, slice(20, 40), 5, 25, np.zeros(3)
    )  # start inside the basin from the (single, noisy) inter-session edge
    out = optimise(est, edges)
    assert np.linalg.norm(out[25, :2] - out[5, :2]) < 0.1
    assert (
        np.abs(relative(out[0], out[20])).max() < 0.2
    )  # pose 20 (session 2's first) is where session 1's first pose is
