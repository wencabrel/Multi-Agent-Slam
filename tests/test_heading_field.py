"""Heading-bias + per-knot scale drift field: zero case, synthetic gyro-bias recovery, and a two-session alignment."""

import numpy as np
import pytest

from core.consensus.heading_field import (
    _knots,
    integrate,
    optimise_heading,
    session_increments,
)
from core.consensus.trajectory_pgo import wrap


def _odometry(n=200, dt=0.1, step=0.5, turn_rate=0.03, seed=0):
    rng = np.random.default_rng(seed)
    yaw = np.cumsum(np.full(n - 1, turn_rate * dt) + 1e-4 * rng.standard_normal(n - 1))
    yaw = np.concatenate([[0.0], yaw])
    d = step * np.stack([np.cos(yaw[:-1]), np.sin(yaw[:-1])], 1)
    p = np.concatenate([[[0.0, 0.0]], np.cumsum(d, axis=0)])
    return np.c_[p, yaw], dt * np.arange(n)


class Edge:
    __slots__ = ("pa", "ia", "pb", "ib", "z", "st", "sr")

    def __init__(self, pa, ia, pb, ib, z, st, sr):
        self.pa, self.ia, self.pb, self.ib, self.z, self.st, self.sr = pa, ia, pb, ib, z, st, sr


def test_zero_case_reproduces_odometry_exactly():
    x0, t = _odometry(n=150)
    incs = session_increments(x0, t)
    ks = _knots(len(x0), 30)
    out = integrate(
        *incs[:3],
        incs[3],
        incs[4],
        ks,
        np.zeros(len(ks)),
        (0.0, 0.0, 0.0),
        s_knots=np.zeros(len(ks)),
    )
    assert np.max(np.linalg.norm(out[:, :2] - x0[:, :2], axis=1)) < 1e-9
    assert np.max(np.abs(wrap(out[:, 2] - x0[:, 2]))) < 1e-9


def test_rigid_placement_applies_as_se2():
    x0, t = _odometry(n=120)
    incs = session_increments(x0, t)
    ks = _knots(len(x0), 40)
    pl = (3.0, -2.0, 0.7)
    out = integrate(
        *incs[:3], incs[3], incs[4], ks, np.zeros(len(ks)), pl, s_knots=np.zeros(len(ks))
    )
    c, s = np.cos(pl[2]), np.sin(pl[2])
    R = np.array([[c, -s], [s, c]])
    expect = x0[:, :2] @ R.T + np.array(pl[:2])
    assert np.max(np.linalg.norm(out[:, :2] - expect, axis=1)) < 1e-9


def test_optimiser_recovers_a_planted_heading_bias():
    """Two sessions share the same path; session 1's gyro has a constant bias.  Inter-session edges should drive the bias field to cancel it."""
    x0, t = _odometry(n=200, dt=0.1, step=0.4, turn_rate=0.01)
    bias = 2e-3  # rad/s, 0.11 deg/s
    # build session 1 by adding the bias to the yaw rate and re-integrating
    dxy_body, dpsi, dt_arr, yaw0, p0 = session_increments(x0, t)
    bad_yaw = np.concatenate([[yaw0], yaw0 + np.cumsum(dpsi + bias * dt_arr)])
    c, s = np.cos(bad_yaw[:-1]), np.sin(bad_yaw[:-1])
    bad_steps = np.stack(
        [c * dxy_body[:, 0] - s * dxy_body[:, 1], s * dxy_body[:, 0] + c * dxy_body[:, 1]], 1
    )
    bad_p = np.concatenate([[p0], p0 + np.cumsum(bad_steps, axis=0)])
    x1 = np.c_[bad_p, bad_yaw]
    # every keyframe is observed as a perfect inter-session edge (identity relative pose)
    edges = [Edge(0, i, 1, i, np.zeros(3), 0.1, np.radians(0.5)) for i in range(0, 200, 10)]
    P = optimise_heading(
        [x0.copy(), x1.copy()],
        edges,
        spacing=40,
        times=[t, t],
        bias_prior=(1e-2,),
        rate_prior=(1e-3,),
        scale_prior=(0.05,),
        scale_rate_prior=(5e-3,),
        gnc_c2=0.0,
    )
    pre = np.linalg.norm(x1[:, :2] - x0[:, :2], axis=1).max()
    err = np.linalg.norm(P[1][:, :2] - x0[:, :2], axis=1).max()
    assert err < 0.6 * pre, f"planted-bias error {pre:.2f} m should drop by >40%; got {err:.3f} m"


def test_optimiser_recovers_a_planted_scale():
    x0, t = _odometry(n=200, dt=0.1, step=0.4, turn_rate=0.01)
    dxy_body, dpsi, dt_arr, yaw0, p0 = session_increments(x0, t)
    scale = 1.03  # 3% over-reported speed
    bad_dxy = scale * dxy_body
    yaw = np.concatenate([[yaw0], yaw0 + np.cumsum(dpsi)])
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    bad_steps = np.stack(
        [c * bad_dxy[:, 0] - s * bad_dxy[:, 1], s * bad_dxy[:, 0] + c * bad_dxy[:, 1]], 1
    )
    bad_p = np.concatenate([[p0], p0 + np.cumsum(bad_steps, axis=0)])
    x1 = np.c_[bad_p, yaw]
    edges = [Edge(0, i, 1, i, np.zeros(3), 0.1, np.radians(0.5)) for i in range(0, 200, 10)]
    P = optimise_heading(
        [x0.copy(), x1.copy()],
        edges,
        spacing=40,
        times=[t, t],
        bias_prior=(1e-3,),
        rate_prior=(1e-4,),
        scale_prior=(0.1,),
        scale_rate_prior=(1e-2,),
        gnc_c2=0.0,
    )
    pre = np.linalg.norm(x1[:, :2] - x0[:, :2], axis=1).max()
    err = np.linalg.norm(P[1][:, :2] - x0[:, :2], axis=1).max()
    assert err < 0.6 * pre, f"planted-scale error {pre:.2f} m should drop by >40%; got {err:.3f} m"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
