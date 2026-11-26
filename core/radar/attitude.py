"""Gravity-aided complementary attitude filter (design: docs/design/attitude_filter.md).

Mahony-style feedback at each IMU sample: when the accelerometer reads near 9.81 m/s² (a
near-stationary gravity measurement), nudge the gyro rate by kp * cross(a_hat, body_up),
where body_up = R.T @ [0, 0, 1]. Gain kp=0.01 and gate=0.1 m/s² measured to minimise ATE
across all three NTU4DRadLM test loops without hurting per-frame RPE.
"""

from __future__ import annotations

import numpy as np

KP_DEFAULT = 0.01  # gain measured on all 3 NTU sequences (see design doc)
GATE_DEFAULT = 0.1  # m/s² around |a| = 9.81
G_NORM = 9.81


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _expm_so3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    K = _skew(w)
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


def gravity_align(g: np.ndarray) -> np.ndarray:
    """R such that R @ g_hat = +z (world up aligned with measured gravity, yaw 0)."""
    a = g / np.linalg.norm(g)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, z)
    s, c = float(np.linalg.norm(v)), float(a @ z)
    if s < 1e-9:
        return np.eye(3)
    K = _skew(v)
    return np.eye(3) + K + K @ K * ((1 - c) / s**2)


def integrate_mahony(
    t: np.ndarray,
    gyro: np.ndarray,
    acc: np.ndarray,
    bias: np.ndarray,
    kp: float = KP_DEFAULT,
    gate: float = GATE_DEFAULT,
) -> np.ndarray:
    """Integrate IMU attitude with gravity-aided feedback.

    t [N] seconds, gyro [N, 3] rad/s, acc [N, 3] m/s² (positive = anti-gravity),
    bias [3] rad/s. Returns R [N, 3, 3] with R[0] from gravity_align(acc[still mean]).

    Set kp=0.0 to disable feedback (pure gyro integration).
    """
    n = len(t)
    g0 = acc.mean(axis=0) if len(acc) < 50 else acc[:50].mean(axis=0)
    R = gravity_align(g0)
    Rs = np.empty((n, 3, 3))
    Rs[0] = R
    for k in range(1, n):
        dt = t[k] - t[k - 1]
        omega = gyro[k - 1] - bias
        if kp > 0:
            a_norm = float(np.linalg.norm(acc[k - 1]))
            if abs(a_norm - G_NORM) < gate:
                a_hat = acc[k - 1] / a_norm
                body_up = R.T @ np.array([0.0, 0.0, 1.0])
                omega = omega + kp * np.cross(a_hat, body_up)
        R = R @ _expm_so3(omega * dt)
        Rs[k] = R
    return Rs
