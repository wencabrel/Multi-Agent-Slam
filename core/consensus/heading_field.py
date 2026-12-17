"""Heading-bias + per-knot scale drift field.

Design: docs/design/riemannian_admm.md

A session's drift is modelled as a smoothly varying yaw-bias rate b(k) [rad/s] at K knots, piecewise-linearly interpolated.

Physical model: the original odometry recorded step lengths ds_i >= 0 and heading changes dpsi_i between keyframes.  A gyro bias b(t) corrupts the
headings; the corrected trajectory re-integrates the same step lengths with corrected headings:

    yaw_c(i) = yaw_c(i-1) + dpsi_i - int_{t_{i-1}}^{t_i} b(t) dt
    p_c(i)   = p_c(i-1) + ds_i * [cos(yaw_c(i-1)), sin(yaw_c(i-1))]

Translation is NOT free: it is the integral of the corrected heading, as the physics of a rolling vehicle / walking IMU demands.  One scalar per knot per
session plus a rigid placement (x0, y0, yaw0) per session.  A pose graph cannot be written in this form without giving up pose-independence.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from core.consensus.riemannian_admm import _scaled
from core.consensus.trajectory_pgo import relative, wrap


def session_increments(x0: np.ndarray, t: np.ndarray):
    """x0 [N, 3] odometry poses (x, y, yaw); t [N] timestamps -> (dxy_body [N-1, 2], dpsi [N-1], dt [N-1], yaw0, p0).

    dxy_body is the inter-keyframe displacement expressed in the odometry's frame at keyframe i.  Not just a scalar step: the vehicle (or handheld radar)
    can translate laterally while rotating.  The corrected trajectory rotates this body-frame step by the corrected heading.
    """
    d = x0[1:, :2] - x0[:-1, :2]
    c, s = np.cos(x0[:-1, 2]), np.sin(x0[:-1, 2])
    dxy_body = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)
    dpsi = wrap(x0[1:, 2] - x0[:-1, 2])
    dt = np.diff(t) if t is not None else np.ones(len(dpsi))
    return dxy_body, dpsi, dt, float(x0[0, 2]), x0[0, :2].copy()


def _knots(n: int, spacing: int) -> np.ndarray:
    k = np.arange(0, n, spacing)
    return k if k[-1] == n - 1 else np.append(k, n - 1)


def integrate(dxy_body, dpsi, dt, yaw0, p0, knots, b, placement, s_knots=None):
    """Integrate the corrected trajectory.  Returns P [N, 3].

    b [K] heading-bias knot values in rad/s (piecewise-linear).
    s_knots [K] per-knot speed-scale deltas: the body-frame step at keyframe i is multiplied by (1 + s(i)).  None or zeros give the unscaled odometry.
    placement (dx, dy, dth) is the SE(2) placement.  With b = 0 and s_knots = 0 and placement = 0 the result is the original odometry.
    """
    n = len(dpsi) + 1
    bi = np.interp(np.arange(n), knots, b)
    db = 0.5 * (bi[:-1] + bi[1:]) * dt  # per-step bias integral (trapezoidal)
    yaw = np.empty(n)
    yaw[0] = yaw0
    yaw[1:] = yaw0 + np.cumsum(dpsi - db)
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    if s_knots is None:
        bx, by = dxy_body[:, 0], dxy_body[:, 1]
    else:
        sl = np.interp(np.arange(n - 1) + 0.5, knots, s_knots)  # scale at step midpoint
        f = 1.0 + sl
        bx, by = f * dxy_body[:, 0], f * dxy_body[:, 1]
    steps = np.stack([c * bx - s * by, s * bx + c * by], 1)
    p = np.empty((n, 2))
    p[0] = p0
    p[1:] = p0 + np.cumsum(steps, axis=0)
    dx, dy, dth = placement
    c, s = np.cos(dth), np.sin(dth)
    P = np.empty((n, 3))
    P[:, 0] = dx + c * p[:, 0] - s * p[:, 1]
    P[:, 1] = dy + s * p[:, 0] + c * p[:, 1]
    P[:, 2] = wrap(yaw + dth)
    return P


def optimise_heading(
    poses,
    inter,
    spacing,
    times=None,
    placement_init=None,
    bias_prior=(
        5e-4,
    ),  # zero-mean prior on each knot b [rad/s]; 5e-4 rad/s = 0.03 deg/s, order of magnitude of a MEMS gyro's slow drift
    rate_prior=(
        5e-4,
    ),  # random-walk prior: expected change in b between knots [rad/s per knot-step]
    scale_prior=(
        0.02,
    ),  # Gaussian prior on each per-knot scale delta; a few percent is the Doppler speed gain error for a 4D radar
    scale_rate_prior=(
        0.01,
    ),  # random-walk prior on per-knot scale: expected change in scale between adjacent knots
    placement_prior=(30.0, 0.2618),
    fixed_session=0,
    gnc_c2=16.0,
    max_nfev=200,
    return_weights=False,
):
    """poses [S][N_s, 3] odometry, inter list of Edge-like (pa, ia, pb, ib, z, st, sr).

    Only inter-session edges are used: odometry 'edges' are automatic because we re-integrate the ORIGINAL increments.
    """
    S = len(poses)
    incs = [session_increments(p, times[s] if times else None) for s, p in enumerate(poses)]
    ks = [_knots(len(p), spacing) for p in poses]
    offK = np.cumsum([0] + [len(k) for k in ks])  # K unknowns per session
    nK = int(offK[-1])
    # parameter layout: [bias knots (nK), scale knots (nK), placement deltas (3 * (S - 1))]
    if placement_init is None:
        placement_init = [(0.0, 0.0, 0.0) for _ in range(S)]
    npla = 3 * (S - 1)
    offB = 0
    offSC = nK
    offPL = 2 * nK

    def unpack(x):
        b = [x[offB + offK[s] : offB + offK[s + 1]] for s in range(S)]
        sc = [x[offSC + offK[s] : offSC + offK[s + 1]] for s in range(S)]
        pl = []
        j = 0
        for s in range(S):
            if s == fixed_session:
                pl.append(np.array(placement_init[s], float))
            else:
                pl.append(x[offPL + 3 * j : offPL + 3 * j + 3] + np.array(placement_init[s], float))
                j += 1
        return b, sc, pl

    def poses_of(x):
        b, sc, pl = unpack(x)
        return [
            integrate(*incs[s][:3], incs[s][3], incs[s][4], ks[s], b[s], pl[s], s_knots=sc[s])
            for s in range(S)
        ]

    def rate_rows(v, sigma):
        return np.diff(v) / sigma

    nrate_b = sum(max(0, len(k) - 1) for k in ks)
    nrate_s = nrate_b
    nbias = nK
    nscale = nK
    w = np.ones(len(inter))

    def res(x):
        P = poses_of(x)
        b, sc, _pl = unpack(x)
        out = []
        for s in range(S):
            out.append(rate_rows(b[s], rate_prior[0]))
        out.append(np.concatenate(b) / bias_prior[0])
        for s in range(S):
            out.append(rate_rows(sc[s], scale_rate_prior[0]))
        out.append(np.concatenate(sc) / scale_prior[0])
        j = 0
        for s in range(S):
            if s == fixed_session:
                continue
            out.append(
                np.array(
                    [
                        x[offPL + 3 * j + 0] / placement_prior[0],
                        x[offPL + 3 * j + 1] / placement_prior[0],
                        x[offPL + 3 * j + 2] / placement_prior[1],
                    ]
                )
            )
            j += 1
        for e, we in zip(inter, w):
            r = relative(P[e.pa][e.ia], P[e.pb][e.ib]) - e.z
            out.append(np.sqrt(we) * _scaled(r, e.st, e.sr))
        return np.concatenate(out)

    ndim = 2 * nK + npla
    x0 = np.zeros(ndim)
    nodo = nrate_b + nbias + nrate_s + nscale + npla

    # dense Jacobian is fine: integrate is coupled across all later keyframes, so most entries are nonzero
    def edge_r2(xv):
        ww = w.copy()
        w[:] = 1.0
        r = res(xv)[nodo:].reshape(-1, 3)
        w[:] = ww
        return (r**2).sum(1)

    if gnc_c2:
        sol = least_squares(res, x0, max_nfev=max_nfev, x_scale="jac")
        xf = sol.x
        e2 = edge_r2(xf)
        if len(e2) and 2 * e2.max() > gnc_c2:
            mu = gnc_c2 / (2 * e2.max() - gnc_c2)
            for _ in range(60):
                lo, hi = mu / (mu + 1) * gnc_c2, (mu + 1) / mu * gnc_c2
                w[:] = np.where(
                    e2 <= lo,
                    1.0,
                    np.where(
                        e2 >= hi, 0.0, np.sqrt(gnc_c2 * mu * (mu + 1) / np.maximum(e2, 1e-12)) - mu
                    ),
                )
                sol = least_squares(res, xf, max_nfev=max_nfev, x_scale="jac")
                xf = sol.x
                e2 = edge_r2(xf)
                if np.all((w == 0) | (w == 1)) and _ > 0:
                    break
                mu *= 1.4
        w[:] = (e2 <= gnc_c2).astype(float)
        sol = least_squares(res, xf, max_nfev=max_nfev, x_scale="jac")
    else:
        sol = least_squares(res, x0, loss="huber", f_scale=3.0, max_nfev=max_nfev, x_scale="jac")

    P = poses_of(sol.x)
    if return_weights:
        return P, (w > 0.5)
    return P
