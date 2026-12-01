"""Vertical drift correction from the ground height seen by two sessions at the same place (Phase 6).

Design: docs/design/riemannian_admm.md

The horizontal fusion leaves z untouched, and after it the vertical drift is most of the remaining 3-D error.  At matched keyframes both sessions see the same ground,
so the difference of their ground heights (odometry frames) measures the difference of their vertical drifts.  The vertical problem is linear and separable from the
horizontal one: a piecewise-linear correction field c_s(i) per session (knots every `spacing` keyframes), residuals
  edge:      (H_a(i) + c_a(i) - H_b(j) - c_b(j)) / sigma_h            with GNC-TLS weights (robust to wrong edges),
  odometry:  (c_s(i+1) - c_s(i)) / sigma_zo                            (drift is slow),
the anchor session's first knot fixed at 0.  H is the world height of the ground estimated from the keyframe's own point window.
"""

from __future__ import annotations

import numpy as np

from core.consensus.drift_field import knot_index


def ground_height(pts: np.ndarray, cnt: np.ndarray, R: np.ndarray, p: np.ndarray, radius: float = 30.0, q: float = 10.0) -> np.ndarray:
    """per keyframe: world height of the ground = the q-th percentile of the world z of the window's points within `radius` m horizontally."""
    H = np.full(len(cnt), np.nan)
    for i in range(len(cnt)):
        P = pts[i, : cnt[i]]
        if len(P) < 20:
            continue
        P = P[np.hypot(P[:, 0], P[:, 1]) < radius]
        if len(P) < 20:
            continue
        H[i] = p[i, 2] + np.percentile((P @ R[i].T)[:, 2], q)
    return H


def fuse_vertical(n_per_session, H, edges, spacing=50, sig_h=1.0, sig_zo=0.2, c2=10.8, anchor=0, iters=60):
    """n_per_session: [n_s]; H: list of [n_s] ground heights; edges: [(sa, ia, sb, ib)] -> list of per-keyframe corrections c_s(i) [n_s] to ADD to z."""
    S = len(n_per_session)
    ks = [knot_index(n, spacing) for n in n_per_session]
    off = np.cumsum([0] + [len(k) for k in ks])

    def basis(s, i):
        k = ks[s]
        j = min(int(np.searchsorted(k, i, side="right") - 1), len(k) - 2)
        a = (i - k[j]) / (k[j + 1] - k[j])
        return (off[s] + j, 1 - a), (off[s] + j + 1, a)

    rows, rhs, wedge = [], [], []
    A_odo = []
    for s in range(S):
        for i in range(n_per_session[s] - 1):
            r = np.zeros(off[-1])
            for (g, wv), sign in ((basis(s, i + 1)[0], 1), (basis(s, i + 1)[1], 1)), ((basis(s, i)[0], -1), (basis(s, i)[1], -1)):
                pass
            for (g, wv) in basis(s, i + 1):
                r[g] += wv
            for (g, wv) in basis(s, i):
                r[g] -= wv
            A_odo.append(r / sig_zo)
    A_odo = np.array(A_odo)
    ok = [(sa, ia, sb, ib) for (sa, ia, sb, ib) in edges if np.isfinite(H[sa][ia]) and np.isfinite(H[sb][ib])]
    A_e, b_e = [], []
    for sa, ia, sb, ib in ok:
        r = np.zeros(off[-1])
        for (g, wv) in basis(sa, ia):
            r[g] += wv
        for (g, wv) in basis(sb, ib):
            r[g] -= wv
        A_e.append(r / sig_h)
        b_e.append(-(H[sa][ia] - H[sb][ib]) / sig_h)
    A_e, b_e = np.array(A_e).reshape(-1, off[-1]), np.array(b_e)
    free = np.array([g for g in range(off[-1]) if g != off[anchor]])
    w = np.ones(len(b_e))
    x = np.zeros(off[-1])

    def solve(w):
        A = np.vstack([A_odo, A_e * np.sqrt(w)[:, None]])[:, free]
        b = np.concatenate([np.zeros(len(A_odo)), b_e * np.sqrt(w)])
        x = np.zeros(off[-1])
        x[free] = np.linalg.lstsq(A, b, rcond=None)[0]
        return x

    if len(b_e):
        x = solve(w)
        e2 = (A_e @ x - b_e) ** 2
        if 2 * e2.max() > c2:                                           # GNC-TLS (Yang et al. 2020)
            mu = c2 / (2 * e2.max() - c2)
            for t in range(iters):
                lo, hi = mu / (mu + 1) * c2, (mu + 1) / mu * c2
                w = np.where(e2 <= lo, 1.0, np.where(e2 >= hi, 0.0, np.sqrt(c2 * mu * (mu + 1) / np.maximum(e2, 1e-12)) - mu))
                x = solve(w)
                e2 = (A_e @ x - b_e) ** 2
                if np.all((w == 0) | (w == 1)) and t > 0:
                    break
                mu *= 1.4
        x = solve((e2 <= c2).astype(float))
    out = []
    for s in range(S):
        c = x[off[s] : off[s + 1]]
        out.append(np.interp(np.arange(n_per_session[s]), ks[s], c))
    return out
