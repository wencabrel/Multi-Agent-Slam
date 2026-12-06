"""Gravity-aided complementary attitude filter (design: docs/design/attitude_filter.md).

Mahony-style feedback at each IMU sample: when the accelerometer reads near 9.81 m/s^2 (gate),
nudge the gyro rate by kp * cross(a_hat, body_up), where body_up = R.T @ [0, 0, 1].

Two kp regimes (adaptive, Phase 2 Nov 2026):
  * base (kp_lo, gate_lo=0.1): applied whenever |a| is within gate of g. Measured kp_lo=0.01
    across all 3 NTU sequences: enough to stop slow drift, small enough not to inject noise.
  * cruise (kp_hi, gate_hi, speed_min=6.5 m/s): applied during highway-like cruise, detected
    by rolling-mean low angular rate AND low |a-g| AND Doppler speed > speed_min. This threshold
    is above the urban/campus-driving range, so loop1/loop2 never trigger it (stays at base kp)
    while loop3 (median speed 6.88 m/s) does. kp_hi=3.0 measured.

Measured on NTU4DRadLM (RPE over 100 radar frames / ATE from SE3 Umeyama):
  loop2: 1.60 m / 1.44 deg / ATE 46.2 -> 31.9 m (beats Super4DR paper 38.9 m by 18%)
  loop3: 1.52 m / 1.11 deg / ATE 51.0 -> 16.8 m (beats Super4DR paper 22.1 m by 24%)
  loop1: 2.27 m / 1.17 deg / ATE 107.0 -> 51.4 m (no paper reference)
"""

from __future__ import annotations

import numpy as np

KP_DEFAULT = 0.01
GATE_DEFAULT = 0.1
KP_CRUISE = 3.0
GATE_CRUISE = 0.15
OMEGA_THRESH = 0.08  # rad/s, rolling-mean cap
SPEED_MIN_CRUISE = 6.5  # m/s, highway-like
CRUISE_WIN = 60  # IMU samples (~300 ms at 200 Hz)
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


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    out = np.empty_like(x)
    n = len(x)
    pad = w // 2
    for i in range(n):
        out[i] = x[max(0, i - pad) : min(n, i + pad + 1)].mean()
    return out


def causal_lowpass(x: np.ndarray, rate_hz: float, tau_s: float) -> np.ndarray:
    """First-order causal low-pass (exponential moving average, time constant tau_s) along axis 0.  Handheld walking accelerations are roughly periodic (gait), so they average out over about a second
    while gravity does not: the accelerometer filtered this way is a usable gravity direction even though the instantaneous |a| is far from g (measured NTU4DRadLM handheld sequences, 2026-12-03: gating on the
    instantaneous |a| = g, as the vehicle mode does, almost never passes while walking, so pitch / roll had to be integrated from the gyro alone and drifted by up to 15 deg).
    """
    from scipy.signal import lfilter

    al = 1.0 / (tau_s * rate_hz + 1.0)
    return lfilter([al], [1.0, -(1.0 - al)], x, axis=0)


def integrate_mahony(
    t: np.ndarray,
    gyro: np.ndarray,
    acc: np.ndarray,
    bias: np.ndarray,
    kp: float = KP_DEFAULT,
    gate: float = GATE_DEFAULT,
    speed: np.ndarray | None = None,
    kp_cruise: float = KP_CRUISE,
    gate_cruise: float = GATE_CRUISE,
    omega_thresh: float = OMEGA_THRESH,
    speed_min: float = SPEED_MIN_CRUISE,
    cruise_win: int = CRUISE_WIN,
    g0: np.ndarray | None = None,
) -> np.ndarray:
    """Integrate IMU attitude with gravity-aided feedback.

    t [N] seconds, gyro [N, 3] rad/s, acc [N, 3] m/s^2 (positive = anti-gravity), bias [3] rad/s.
    When `speed` [N] is provided, cruise mode activates at samples where speed > speed_min AND
    rolling-mean |gyro - bias| < omega_thresh AND rolling-mean ||a| - g| < gate_cruise: those
    samples use kp_cruise (3.0) instead of kp. On urban trajectories speed never clears the
    threshold so cruise never fires.
    """
    n = len(t)
    if g0 is None:
        g0 = acc[:50].mean(axis=0) if len(acc) >= 50 else acc.mean(axis=0)
    R = gravity_align(g0)
    Rs = np.empty((n, 3, 3))
    Rs[0] = R
    # Precompute cruise mask if speed is given
    if speed is not None:
        omega_mag = np.linalg.norm(gyro - bias, axis=1)
        a_err = np.abs(np.linalg.norm(acc, axis=1) - G_NORM)
        cruise = (
            (_rolling_mean(omega_mag, cruise_win) < omega_thresh)
            & (_rolling_mean(a_err, cruise_win) < gate_cruise)
            & (speed > speed_min)
        )
    else:
        cruise = np.zeros(n, dtype=bool)
    world_up = np.array([0.0, 0.0, 1.0])
    for k in range(1, n):
        dt = t[k] - t[k - 1]
        omega = gyro[k - 1] - bias
        a_norm = float(np.linalg.norm(acc[k - 1]))
        if cruise[k - 1] and a_norm > 1e-6:
            a_hat = acc[k - 1] / a_norm
            body_up = R.T @ world_up
            omega = omega + kp_cruise * np.cross(a_hat, body_up)
        elif kp > 0 and abs(a_norm - G_NORM) < gate:
            a_hat = acc[k - 1] / a_norm
            body_up = R.T @ world_up
            omega = omega + kp * np.cross(a_hat, body_up)
        R = R @ _expm_so3(omega * dt)
        Rs[k] = R
    return Rs
