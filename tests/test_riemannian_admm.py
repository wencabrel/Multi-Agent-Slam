"""Tests of core.consensus.riemannian_admm (synthetic).  Design: docs/design/riemannian_admm.md"""

import numpy as np

from core.consensus.riemannian_admm import Edge, admm, objective, se2_exp, se2_log
from core.consensus.trajectory_pgo import relative


def test_log_exp_roundtrip():
    for v in ([1.0, -2.0, 0.7], [0.3, 0.1, -2.5], [5.0, 4.0, 1e-12]):
        assert np.allclose(se2_log(se2_exp(np.array(v))), v, atol=1e-9)


def _two_sessions(seed=0, n=25):
    r = np.random.default_rng(seed)
    gt = [np.zeros(3)]
    for _ in range(n - 1):
        th = gt[-1][2] + 0.08
        gt.append(gt[-1] + np.array([np.cos(th), np.sin(th), 0]) * 5 + np.array([0, 0, 0.08]))
    gt = np.array(gt)

    def drifting(P):
        out = [P[0].copy()]
        for k in range(len(P) - 1):
            z = (
                relative(P[k], P[k + 1])
                + np.array([0.15, 0.0, 0.01])
                + r.normal(0, [0.05, 0.05, 0.003])
            )
            c, s = np.cos(out[-1][2]), np.sin(out[-1][2])
            out.append(out[-1] + np.array([c * z[0] - s * z[1], s * z[0] + c * z[1], z[2]]))
        return np.array(out)

    A, B = drifting(gt), drifting(gt)  # the same path, two sessions with independent drift
    return gt, A, B


def _problem():
    gt, A, B = _two_sessions()
    n = len(gt)
    odo = [
        [(k, k + 1, relative(A[k], A[k + 1]), 0.1, 0.01) for k in range(n - 1)],
        [(k, k + 1, relative(B[k], B[k + 1]), 0.1, 0.01) for k in range(n - 1)],
    ]
    # same path: A's node k and B's node k are the same place, the relative pose of B's node in A's node frame is zero
    inter = [Edge(0, k, 1, k, np.zeros(3), 0.2, 0.02) for k in (3, 12, 20)]
    return A, B, odo, inter


def test_per_pose_admm_reduces_the_cost_but_has_a_slow_tail():
    # measured and documented: the per-pose ADMM gets most of the way and then converges slowly (ill-conditioned: stiff odometry chains, weak coupling)
    A, B, odo, inter = _problem()
    j0 = objective([A, B], odo, inter)
    P, hist = admm([A, B], odo, inter, rho=1.0, iters=60, tol=1e-4)
    assert objective(P, odo, inter) < 0.2 * j0
    assert hist[-1]["primal_m"] < 0.05


def test_drift_field_admm_matches_its_centralised_optimum():
    from core.consensus.central_field import optimise_fields

    A, B, odo, inter = _problem()
    C = optimise_fields([A, B], odo, inter, spacing=6)
    P, hist = admm(
        [A, B], odo, inter, rho=0.05, iters=400, tol=1e-4, knot_spacing=6, alpha=1.8, adapt=False
    )
    assert hist[-1]["primal_m"] < 1e-3
    assert max(np.abs(P[s][:, :2] - C[s][:, :2]).max() for s in range(2)) < 0.05
    assert objective(P, odo, inter) <= objective(C, odo, inter) * 1.01 + 1e-6
