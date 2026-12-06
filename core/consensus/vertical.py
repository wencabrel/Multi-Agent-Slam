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


def ground_height(
    pts: np.ndarray,
    cnt: np.ndarray,
    R: np.ndarray,
    p: np.ndarray,
    radius: float = 30.0,
    q: float = 10.0,
) -> np.ndarray:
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


def fuse_vertical(
    n_per_session,
    H,
    edges,
    spacing=50,
    sig_h=1.0,
    sig_zo=0.2,
    c2=10.8,
    anchor=0,
    iters=60,
    estimate_variances=True,
    vc_iters=30,
    return_info=False,
):
    """n_per_session: [n_s]; H: list of [n_s] ground heights; edges: [(sa, ia, sb, ib)] -> list of per-keyframe corrections c_s(i) [n_s] to ADD to z.

    estimate_variances: per-session drift-rate sigma (sig_zo_s) and the edge sigma are estimated from the data (Helmert / REML-type: sigma^2 <- sigma^2 * sum r^2 / sum redundancy
    of the group), on the edges kept by the first GNC pass.  A session that needs a large correction gets a large variance and absorbs it; a consistent session stays stiff
    instead of being dragged toward the others (no absolute vertical reference exists: only the sessions' mutual consistency).  No reference is used.
    """
    S = len(n_per_session)
    ks = [knot_index(n, spacing) for n in n_per_session]
    off = np.cumsum([0] + [len(k) for k in ks])

    def basis(s, i):
        k = ks[s]
        j = min(int(np.searchsorted(k, i, side="right") - 1), len(k) - 2)
        a = (i - k[j]) / (k[j + 1] - k[j])
        return (off[s] + j, 1 - a), (off[s] + j + 1, a)

    A_odo = []
    for s in range(S):
        for i in range(n_per_session[s] - 1):
            r = np.zeros(off[-1])
            for (g, wv), sign in ((basis(s, i + 1)[0], 1), (basis(s, i + 1)[1], 1)), (
                (basis(s, i)[0], -1),
                (basis(s, i)[1], -1),
            ):
                pass
            for g, wv in basis(s, i + 1):
                r[g] += wv
            for g, wv in basis(s, i):
                r[g] -= wv
            A_odo.append(r / sig_zo)
    A_odo = np.array(A_odo)
    sess_of_row = np.concatenate([[s] * (n_per_session[s] - 1) for s in range(S)])
    A_odo = A_odo * sig_zo  # unscaled: the per-session sigma is applied below
    ok = [
        (sa, ia, sb, ib)
        for (sa, ia, sb, ib) in edges
        if np.isfinite(H[sa][ia]) and np.isfinite(H[sb][ib])
    ]
    A_e, b_e = [], []
    for sa, ia, sb, ib in ok:
        r = np.zeros(off[-1])
        for g, wv in basis(sa, ia):
            r[g] += wv
        for g, wv in basis(sb, ib):
            r[g] -= wv
        A_e.append(r / sig_h)
        b_e.append(-(H[sa][ia] - H[sb][ib]) / sig_h)
    A_e, b_e = np.array(A_e).reshape(-1, off[-1]), np.array(b_e)
    free = np.array([g for g in range(off[-1]) if g != off[anchor]])
    w = np.ones(len(b_e))
    x = np.zeros(off[-1])

    sz = np.full(
        S, 1.0 if estimate_variances else float(sig_zo)
    )  # estimation starts from a loose drift prior whatever the arguments: a stiff start rejects every edge
    sh = 1.0 if estimate_variances else float(sig_h)
    A_e_raw, b_e_raw = A_e * sig_h, b_e * sig_h  # unscaled edge rows

    def scaled(w):
        Ao = A_odo / sz[sess_of_row][:, None]
        Ae = A_e_raw / sh * np.sqrt(w)[:, None]
        return np.vstack([Ao, Ae])[:, free], np.concatenate(
            [np.zeros(len(Ao)), b_e_raw / sh * np.sqrt(w)]
        )

    def solve(w):
        A, b = scaled(w)
        x = np.zeros(off[-1])
        x[free] = np.linalg.lstsq(A, b, rcond=None)[0]
        return x

    A_e, b_e = A_e_raw / sh, b_e_raw / sh

    if len(b_e):
        x = solve(w)
        e2 = (A_e @ x - b_e) ** 2
        if 2 * e2.max() > c2:  # GNC-TLS (Yang et al. 2020)
            mu = c2 / (2 * e2.max() - c2)
            for t in range(iters):
                lo, hi = mu / (mu + 1) * c2, (mu + 1) / mu * c2
                w = np.where(
                    e2 <= lo,
                    1.0,
                    np.where(
                        e2 >= hi, 0.0, np.sqrt(c2 * mu * (mu + 1) / np.maximum(e2, 1e-12)) - mu
                    ),
                )
                x = solve(w)
                e2 = (A_e @ x - b_e) ** 2
                if np.all((w == 0) | (w == 1)) and t > 0:
                    break
                mu *= 1.4
        w = (e2 <= c2).astype(float)
        x = solve(w)
        if estimate_variances and w.sum() > 5:
            # start-independent initialisation (a stiff or a loose user start collapses to "no correction": all variances on their bounds): loose drift prior so the
            # edges dominate, edge sigma from the robust spread (MAD) of that fit's residuals on the kept edges
            sz[:] = 1.0
            sh = 1.0
            x = solve(w)
            res_e = (A_e_raw @ x - b_e_raw)[w > 0.5]
            sh = float(np.clip(1.4826 * np.median(np.abs(res_e - np.median(res_e))), 0.3, 20.0))
            x = solve(w)
            for _ in range(vc_iters):
                A, b = scaled(w)
                r = A @ x[free] - b
                h = np.einsum("ij,jk,ik->i", A, np.linalg.pinv(A.T @ A), A)
                n_odo = len(A_odo)
                ch = 0.0
                for s_ in range(S):
                    m_ = sess_of_row == s_
                    red = float((1 - h[:n_odo][m_]).sum())
                    if red > 1.0:
                        f = float(np.sqrt((r[:n_odo][m_] ** 2).sum() / red))
                        sz[s_] = float(
                            np.clip(sz[s_] * np.sqrt(f), 0.01, 5.0)
                        )  # damped; bounded to sensible drift rates (m per keyframe)
                        ch = max(ch, abs(np.log(f)))
                em = np.concatenate([np.zeros(n_odo, bool), w > 0.5])
                red_e = float((1 - h[em]).sum())
                if red_e > 1.0:
                    f = float(np.sqrt((r[em] ** 2).sum() / red_e))
                    sh = float(np.clip(sh * np.sqrt(f), 0.1, 20.0))
                    ch = max(ch, abs(np.log(f)))
                x = solve(w)
                if ch < 1e-3:
                    break
    out = []
    for s in range(S):
        c = x[off[s] : off[s + 1]]
        out.append(np.interp(np.arange(n_per_session[s]), ks[s], c))
    if return_info:
        return out, {
            "sigma_drift_per_keyframe_m": [round(float(v), 4) for v in sz],
            "sigma_edge_m": round(float(sh), 3),
            "edges_kept": int(w.sum()) if len(b_e) else 0,
            "edges": int(len(b_e)),
        }
    return out
