"""Diagnostics-enabled copy of core.consensus.heading_field.optimise_heading (GV2 spec P0/E2/E3/E5).

The repository module is NOT modified. With every new option at its default, `optimise_heading_diag` performs exactly the same sequence of
least_squares calls with the same residuals as the repository function; tests/test_hf_diag.py asserts bit-identical poses.

New options (all opt-in):
  return_diag       return (poses, diag) with per-stage solver statistics, knots, placement, edge weights, x0 poses, J_final
  freeze            None | "bias" | "scale" | "both": those columns are dropped from the free set (value fixed at 0)
  long_only         E2-g: the scale factor multiplies dxy_body[:, 0] only
  odom_anchor       (sigma_t, sigma_r, stride): E3 odometry residuals r = relative(P_i, P_i+1) - relative(x0_i, x0_i+1)
  release_after     E5: for the first N continuation solves (initial solve counts as the first) bias and scale stay frozen at 0
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from core.consensus.heading_field import _knots, session_increments
from core.consensus.riemannian_admm import _scaled
from core.consensus.trajectory_pgo import relative, wrap


def integrate_v(dxy_body, dpsi, dt, yaw0, p0, knots, b, placement, s_knots=None, long_only=False):
    """as heading_field.integrate, with the optional longitudinal-only scale."""
    n = len(dpsi) + 1
    bi = np.interp(np.arange(n), knots, b)
    db = 0.5 * (bi[:-1] + bi[1:]) * dt
    yaw = np.empty(n)
    yaw[0] = yaw0
    yaw[1:] = yaw0 + np.cumsum(dpsi - db)
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    if s_knots is None:
        bx, by = dxy_body[:, 0], dxy_body[:, 1]
    else:
        sl = np.interp(np.arange(n - 1) + 0.5, knots, s_knots)
        f = 1.0 + sl
        bx = f * dxy_body[:, 0]
        by = dxy_body[:, 1] if long_only else f * dxy_body[:, 1]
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


def rel_v(A, B):
    """vectorised trajectory_pgo.relative for arrays [M,3]."""
    c, s = np.cos(A[:, 2]), np.sin(A[:, 2])
    d = B[:, :2] - A[:, :2]
    return np.stack(
        [c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], wrap(B[:, 2] - A[:, 2])], 1
    )


def optimise_heading_diag(
    poses,
    inter,
    spacing,
    times=None,
    placement_init=None,
    bias_prior=(5e-4,),
    rate_prior=(5e-4,),
    scale_prior=(0.02,),
    scale_rate_prior=(0.01,),
    placement_prior=(30.0, 0.2618),
    fixed_session=0,
    gnc_c2=16.0,
    max_nfev=200,
    return_weights=False,
    *,
    return_diag=False,
    freeze=None,
    long_only=False,
    odom_anchor=None,
    release_after=0,
):
    S = len(poses)
    incs = [session_increments(p, times[s] if times else None) for s, p in enumerate(poses)]
    ks = [_knots(len(p), spacing) for p in poses]
    offK = np.cumsum([0] + [len(k) for k in ks])
    nK = int(offK[-1])
    if placement_init is None:
        placement_init = [(0.0, 0.0, 0.0) for _ in range(S)]
    npla = 3 * (S - 1)
    offB, offSC, offPL = 0, nK, 2 * nK

    def unpack(x):
        b = [x[offB + offK[s] : offB + offK[s + 1]] for s in range(S)]
        sc = [x[offSC + offK[s] : offSC + offK[s + 1]] for s in range(S)]
        pl, j = [], 0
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
            integrate_v(
                *incs[s][:3],
                incs[s][3],
                incs[s][4],
                ks[s],
                b[s],
                pl[s],
                s_knots=sc[s],
                long_only=long_only,
            )
            for s in range(S)
        ]

    nrate = sum(max(0, len(k) - 1) for k in ks)
    w = np.ones(len(inter))
    if odom_anchor is not None:
        st_o, sr_o, stride = odom_anchor
        anchor_idx = []
        for s in range(S):
            idx = np.arange(0, len(poses[s]) - 1, stride)
            anchor_idx.append(idx)
        z_rec = [rel_v(poses[s][ix], poses[s][ix + 1]) for s, ix in enumerate(anchor_idx)]
    n_anchor = 0 if odom_anchor is None else int(sum(len(i) for i in anchor_idx)) * 3

    def res(x):
        P = poses_of(x)
        b, sc, _pl = unpack(x)
        out = []
        for s in range(S):
            out.append(np.diff(b[s]) / rate_prior[0])
        out.append(np.concatenate(b) / bias_prior[0])
        for s in range(S):
            out.append(np.diff(sc[s]) / scale_rate_prior[0])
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
        if odom_anchor is not None:
            for s in range(S):
                ix = anchor_idx[s]
                r = rel_v(P[s][ix], P[s][ix + 1]) - z_rec[s]
                r = np.stack([r[:, 0] / st_o, r[:, 1] / st_o, wrap(r[:, 2]) / sr_o], 1)
                out.append(r.reshape(-1))
        for e, we in zip(inter, w):
            r = relative(P[e.pa][e.ia], P[e.pb][e.ib]) - e.z
            out.append(np.sqrt(we) * _scaled(r, e.st, e.sr))
        return np.concatenate(out)

    ndim = 2 * nK + npla
    x0 = np.zeros(ndim)
    nodo = nrate + nK + nrate + nK + npla + n_anchor  # rows before the inter-session block

    def edge_r2(xv):
        ww = w.copy()
        w[:] = 1.0
        r = res(xv)[nodo:].reshape(-1, 3)
        w[:] = ww
        return (r**2).sum(1)

    mask_field = np.zeros(ndim, bool)
    mask_field[:2] = True  # placeholder to keep shape
    bias_cols = np.arange(0, nK)
    scale_cols = np.arange(nK, 2 * nK)
    dead = np.array([], int)
    if freeze in ("bias", "both"):
        dead = np.concatenate([dead, bias_cols])
    if freeze in ("scale", "both"):
        dead = np.concatenate([dead, scale_cols])
    field_cols = np.concatenate([bias_cols, scale_cols])

    diag = {"stages": [], "gnc_iters": 0, "nfev_total": 0, "njev_total": 0}

    def solve(xstart, stage, mu=None, hold_field=False):
        """least_squares over the free columns: all minus `freeze` columns, minus the field columns while hold_field."""
        gone = np.union1d(dead, field_cols) if hold_field else dead
        free = np.setdiff1d(np.arange(ndim), gone)
        base = xstart.copy()
        base[gone] = 0.0

        def f(z):
            xx = base.copy()
            xx[free] = z
            return res(xx)

        cost0 = 0.5 * float(np.sum(res(base) ** 2))
        sol = least_squares(f, base[free], max_nfev=max_nfev, x_scale="jac")
        xx = base.copy()
        xx[free] = sol.x
        diag["stages"].append(
            {
                "stage": stage,
                "nfev": int(sol.nfev),
                "njev": int(sol.njev) if sol.njev is not None else 0,
                "cost_start": cost0,
                "cost_end": float(sol.cost),
                "optimality": float(sol.optimality),
                "status": int(sol.status),
                "mu": None if mu is None else float(mu),
                "n_edges_w1": int((w > 0.5).sum()),
                "field_held_at_zero": bool(hold_field),
            }
        )
        diag["nfev_total"] += int(sol.nfev)
        diag["njev_total"] += int(sol.njev) if sol.njev is not None else 0
        return xx, sol, free

    sol = None
    free_last = None
    if gnc_c2:
        hold = release_after > 0
        xf, sol, free_last = solve(x0, "init", hold_field=hold)
        e2 = edge_r2(xf)
        if len(e2) and 2 * e2.max() > gnc_c2:
            mu = gnc_c2 / (2 * e2.max() - gnc_c2)
            for it in range(60):
                lo, hi = mu / (mu + 1) * gnc_c2, (mu + 1) / mu * gnc_c2
                w[:] = np.where(
                    e2 <= lo,
                    1.0,
                    np.where(
                        e2 >= hi, 0.0, np.sqrt(gnc_c2 * mu * (mu + 1) / np.maximum(e2, 1e-12)) - mu
                    ),
                )
                hold = (it + 1) < release_after  # init counts as continuation solve 0
                xf, sol, free_last = solve(xf, f"gnc_{it}", mu=mu, hold_field=hold)
                diag["gnc_iters"] += 1
                e2 = edge_r2(xf)
                if np.all((w == 0) | (w == 1)) and it > 0 and not hold:
                    break
                mu *= 1.4
        w[:] = (e2 <= gnc_c2).astype(float)
        xf, sol, free_last = solve(xf, "polish")
    else:
        # Huber path: loss argument on the same free set
        gone = dead
        free = np.setdiff1d(np.arange(ndim), gone)
        base = x0.copy()

        def f(z):
            xx = base.copy()
            xx[free] = z
            return res(xx)

        cost0 = 0.5 * float(np.sum(res(base) ** 2))
        sol = least_squares(
            f, base[free], loss="huber", f_scale=3.0, max_nfev=max_nfev, x_scale="jac"
        )
        xf = base.copy()
        xf[free] = sol.x
        free_last = free
        diag["stages"].append(
            {
                "stage": "huber",
                "nfev": int(sol.nfev),
                "njev": int(sol.njev) if sol.njev is not None else 0,
                "cost_start": cost0,
                "cost_end": float(sol.cost),
                "optimality": float(sol.optimality),
                "status": int(sol.status),
                "mu": None,
                "n_edges_w1": int(len(inter)),
                "field_held_at_zero": False,
            }
        )
        diag["nfev_total"] += int(sol.nfev)
        diag["njev_total"] += int(sol.njev) if sol.njev is not None else 0

    P = poses_of(xf)
    if not return_diag:
        return (P, (w > 0.5)) if return_weights else P
    b, sc, _ = unpack(xf)
    jac = np.zeros((len(sol.fun), ndim))
    jac[:, free_last] = sol.jac if not hasattr(sol.jac, "toarray") else sol.jac.toarray()
    diag.update(
        {
            "b_knots": [np.array(v) for v in b],
            "s_knots": [np.array(v) for v in sc],
            "placement": xf[offPL:].copy(),
            "edge_weights": w.copy(),
            "x0_poses": poses_of(np.zeros(ndim)),
            "J_final": jac,
            "row_blocks": {
                "n_rate_b": nrate,
                "n_bias": nK,
                "n_rate_s": nrate,
                "n_scale": nK,
                "n_placement": npla,
                "n_anchor": n_anchor,
                "n_edges3": 3 * len(inter),
            },
            "knots": [k.copy() for k in ks],
            "x_final": xf.copy(),
        }
    )
    return P, diag
