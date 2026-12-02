"""central_field.optimise_fields: absolute position fixes with an unknown external frame, and the zero-mean drift prior."""

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.trajectory_pgo import relative


def _toy():
    n = 120
    s = np.linspace(0, 1, n)
    truth = np.stack([100 * np.cos(2 * s), 100 * np.sin(2 * s), 2 * s + np.pi / 2], 1)
    drift = np.stack([0.4 * np.arange(n) * 0.1, 0.2 * np.arange(n) * 0.1, np.zeros(n)], 1)      # a growing offset in the odometry
    est = truth + drift
    odo = [[(k, k + 1, relative(truth[k], truth[k + 1]), 0.05, 0.005) for k in range(n - 1)]]
    return truth, est, odo


def test_fixes_remove_drift_and_recover_the_external_frame():
    truth, est, odo = _toy()
    th, t = 0.7, np.array([500.0, -300.0])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ext = truth[:, :2] @ R.T + t                                    # external (GNSS-like) frame, unrelated to the odometry frame
    fixes = [(0, k, ext[k]) for k in range(0, 120, 15)]
    F = optimise_fields([est.copy()], odo, [], 10, drift_prior=(30.0, 0.26), absolute=(fixes, 1.0))[0]
    def ate(X):                                                      # after one rigid alignment, as in the experiments (the output frame is the odometry frame up to a weakly priored gauge)
        A, B = X[:, :2], truth[:, :2]
        ma, mb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
        Rm = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        return float(np.sqrt(np.mean(np.sum(((A - ma) @ Rm.T + mb - B) ** 2, 1))))

    assert ate(F) < 0.5 * ate(est)


def test_defaults_unchanged_without_the_new_options():
    truth, est, odo = _toy()
    a = optimise_fields([est.copy()], odo, [], 10)[0]
    b = optimise_fields([est.copy()], odo, [], 10, drift_prior=None, absolute=None)[0]
    assert np.allclose(a, b)
