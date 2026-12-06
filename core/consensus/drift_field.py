"""Smooth drift-correction field for a session's SE(2) keyframe poses (Phase 6).

Design: docs/design/riemannian_admm.md

Odometry error between loop closures is smooth (heading bias, scale), so a session's correction is parametrised by a few knots: X(k) = exp(c(k)) o X0(k), with
c(k) the piecewise-linear interpolation of the tangent vectors at the knots.  This cuts the unknowns of a session from 3 N to 3 K (K << N), which is what makes the
decentralised problem well conditioned (the odometry edges between neighbours keep the field smooth by cost as well).
"""

from __future__ import annotations

import numpy as np


def knot_index(n: int, spacing: int) -> np.ndarray:
    k = np.arange(0, n, spacing)
    return k if k[-1] == n - 1 else np.append(k, n - 1)


def _exp(v: np.ndarray) -> np.ndarray:
    th = v[:, 2]
    small = np.abs(th) < 1e-9
    ths = np.where(small, 1.0, th)
    a, b = np.where(small, 1.0, np.sin(th) / ths), np.where(small, 0.0, (1 - np.cos(th)) / ths)
    return np.stack([a * v[:, 0] - b * v[:, 1], b * v[:, 0] + a * v[:, 1], th], 1)


def apply_field(
    x0: np.ndarray, knots: np.ndarray, c: np.ndarray, local: bool = False
) -> np.ndarray:
    """x0 [N, 3] initial poses, knots [K] indices, c [K, 3] tangent corrections -> corrected poses [N, 3].

    local=False (Phase 6 form): X(k) = exp(c(k)) o X0(k), the correction rotates about the WORLD ORIGIN, so a heading change between two knots moves every keyframe in between by
    (heading change) x (its distance from the origin): an arbitrary point (the first session's start).  Measured 2026-12-04 on the Phase 6.5 field-of-view pair (library, path up to ~300 m from the
    origin): the field moved keyframes 2.8-6.8 m while the two sessions disagreed by 2.8 m rms, and the map F-score fell.
    local=True: X(k) = (x0(k) + t(k), theta0(k) + theta(k)): the heading turns about the keyframe itself and the translation is added, so the distortion an odometry edge sees depends on the step length
    (about 10 m), not on where the origin happens to be.  A constant c is then not a rigid motion of the session (the rigid part is the placement's job).
    """
    n = len(x0)
    i = np.arange(n)
    t = np.stack([np.interp(i, knots, c[:, d]) for d in range(3)], 1)
    if local:
        out = x0.copy()
        out[:, :2] = x0[:, :2] + t[:, :2]
        out[:, 2] = (x0[:, 2] + t[:, 2] + np.pi) % (2 * np.pi) - np.pi
        return out
    C = _exp(t)
    ct, st = np.cos(C[:, 2]), np.sin(C[:, 2])
    out = np.empty_like(x0)
    out[:, 0] = C[:, 0] + ct * x0[:, 0] - st * x0[:, 1]
    out[:, 1] = C[:, 1] + st * x0[:, 0] + ct * x0[:, 1]
    out[:, 2] = (C[:, 2] + x0[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return out
