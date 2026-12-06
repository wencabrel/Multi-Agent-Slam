"""Decentralised consensus ADMM for multi-session SE(2) pose-graph fusion (Phase 6).

Design: docs/design/riemannian_admm.md

Agents are sessions.  An inter-session edge (p in agent a, q in agent b) is owned by a, which keeps a copy y of q's pose; the consensus variable z (the pose of q)
is shared with b.  Residuals are left-invariant se(2) logs, log(z^-1 p); the dual is a tangent vector.  Only separator poses are exchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from core.consensus.drift_field import apply_field, knot_index
from core.consensus.trajectory_pgo import compose, relative, wrap


def se2_log(r: np.ndarray) -> np.ndarray:
    """(x, y, yaw) relative pose -> tangent (vx, vy, yaw) = (V^-1 t, yaw)."""
    th = r[2]
    if abs(th) < 1e-9:
        return np.array([r[0], r[1], th])
    a, b = np.sin(th) / th, (1 - np.cos(th)) / th
    d = a * a + b * b
    return np.array([(a * r[0] + b * r[1]) / d, (-b * r[0] + a * r[1]) / d, th])


def se2_exp(v: np.ndarray) -> np.ndarray:
    th = v[2]
    if abs(th) < 1e-9:
        return np.array([v[0], v[1], th])
    a, b = np.sin(th) / th, (1 - np.cos(th)) / th
    return np.array([a * v[0] - b * v[1], b * v[0] + a * v[1], th])


def midpoint(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """geodesic midpoint of two SE(2) poses."""
    return compose(p, se2_exp(0.5 * se2_log(relative(p, q))))


class Edge:
    __slots__ = ("pa", "ia", "pb", "ib", "z", "st", "sr")

    def __init__(self, pa, ia, pb, ib, z, st, sr):
        self.pa, self.ia, self.pb, self.ib, self.z, self.st, self.sr = (
            pa,
            ia,
            pb,
            ib,
            np.asarray(z, float),
            st,
            sr,
        )


def _scaled(v, st, sr):
    return np.array([v[0] / st, v[1] / st, wrap(v[2]) / sr])


def objective(poses, odo, inter) -> float:
    """sum of squared sigma-normalised residuals of the odometry and the inter-session edges (the centralised problem's cost)."""
    c = 0.0
    for s, edges in enumerate(odo):
        for i, j, z, st, sr in edges:
            c += float(np.sum(_scaled(relative(poses[s][i], poses[s][j]) - z, st, sr) ** 2))
    for e in inter:
        c += float(
            np.sum(_scaled(relative(poses[e.pa][e.ia], poses[e.pb][e.ib]) - e.z, e.st, e.sr) ** 2)
        )
    return c


def admm(
    poses,
    odo,
    inter,
    rho=1.0,
    rho_max=100.0,
    iters=50,
    tol=1e-3,
    fixed=(0, 0),
    local_nfev=8,
    adapt=True,
    grow_iters=0,
    knot_spacing=None,
    alpha=1.0,
    callback=None,
    gnc_c2=None,
    gnc_rate=1.4,
    field_prior=(10.0, 0.01745),
):
    """poses: list of [n_s, 3] initial per session (a common frame); odo: per-session [(i, j, z, st, sr)]; inter: list of Edge.
    rho grows geometrically from `rho` to `rho_max` over `grow_iters` iterations when grow_iters > 0 (a small penalty lets the agents move into agreement, a large one then
    enforces it; a fixed rho does one or the other: measured); otherwise residual balancing if `adapt`.
    -> (poses, history) ; history = per-iteration dict(primal_m, dual, rho, bytes)."""
    S = len(poses)
    rho_init = rho
    X0 = [p.copy() for p in poses]
    X = [p.copy() for p in poses]
    if knot_spacing:  # unknowns of an agent = the drift-field knots (X = field applied to X0)
        ks = [knot_index(len(p), knot_spacing) for p in poses]
        Ck = [np.zeros((len(k), 3)) for k in ks]
    z = [X[e.pb][e.ib].copy() for e in inter]
    y = [X[e.pb][e.ib].copy() for e in inter]
    ua = [np.zeros(3) for _ in inter]
    ub = [np.zeros(3) for _ in inter]
    owned = [[k for k, e in enumerate(inter) if e.pa == s] for s in range(S)]
    right = [[k for k, e in enumerate(inter) if e.pb == s] for s in range(S)]
    hist = []
    # NOTE: gnc_c2 (owner-computed GNC weights inside the ADMM) is unstable with >= 20% wrong edges (diverges): the early iterations cannot tell good edges from wrong ones
    # while the sessions are still far apart.  Use the one-shot edge audit (central_field.optimise_fields(..., return_weights=True)) and run the ADMM on the kept edges.
    wgt = np.ones(
        len(inter)
    )  # GNC-TLS weights of the inter-session edges; the OWNER agent computes them from its own residual
    mu = None
    for it in range(iters):
        # ---- local steps (parallel over agents; each uses the shared z of the previous iteration)
        for s in range(S):
            if knot_spacing:
                nvar = len(ks[s])
                free = [
                    k for k in range(nvar) if not (k == 0 and s == fixed[0])
                ]  # gauge: the first knot of the anchor session stays at 0
                base = Ck[s]
            else:
                nvar = len(X[s])
                free = [k for k in range(nvar) if (s, k) != tuple(fixed)]
                base = X[s]
            idx = {k: n for n, k in enumerate(free)}
            ne = len(owned[s])
            x0 = np.concatenate(
                [
                    base[free].ravel(),
                    np.concatenate([y[k] for k in owned[s]]) if ne else np.zeros(0),
                ]
            )
            nfree = 3 * len(free)

            def blocks(node, s=s, idx=idx):
                if knot_spacing:
                    j = (
                        min(int(np.searchsorted(ks[s], node, side="right") - 1), len(ks[s]) - 2)
                        if len(ks[s]) > 1
                        else 0
                    )
                    return [idx[q] for q in (j, min(j + 1, len(ks[s]) - 1)) if q in idx]
                return [idx[node]] if node in idx else []

            def unpack(x, s=s, base=base, free=free, nfree=nfree):
                B = base.copy()
                B[free] = x[:nfree].reshape(-1, 3)
                return (
                    (apply_field(X0[s], ks[s], B) if knot_spacing else B),
                    B,
                    x[nfree:].reshape(-1, 3),
                )

            def res(x, s=s):
                P, _B, Y = unpack(x)
                out = []
                for i, j, zz, st, sr in odo[s]:
                    out.append(_scaled(relative(P[i], P[j]) - zz, st, sr))
                for n, k in enumerate(owned[s]):
                    e = inter[k]
                    out.append(np.sqrt(wgt[k]) * _scaled(relative(P[e.ia], Y[n]) - e.z, e.st, e.sr))
                    out.append(
                        np.sqrt(rho) * _scaled(se2_log(relative(z[k], Y[n])) + ua[k], e.st, e.sr)
                    )
                for k in right[s]:
                    e = inter[k]
                    out.append(
                        np.sqrt(rho) * _scaled(se2_log(relative(z[k], P[e.ib])) + ub[k], e.st, e.sr)
                    )
                if (
                    knot_spacing and field_prior
                ):  # weak prior on the field increments (bounds the drift rate, removes the unobservable slow global rotation)
                    out.append(
                        (
                            np.diff(_B, axis=0)
                            / np.array([field_prior[0], field_prior[0], field_prior[1]])
                        ).ravel()
                    )
                return np.concatenate(out)

            r0 = len(odo[s]) + 2 * ne + len(right[s])
            Sp = lil_matrix((3 * r0, len(x0)), dtype=int)
            row = 0
            for i, j, *_ in odo[s]:
                for blk in set(blocks(i) + blocks(j)):
                    Sp[3 * row : 3 * row + 3, 3 * blk : 3 * blk + 3] = 1
                row += 1
            for n, k in enumerate(owned[s]):
                e = inter[k]
                for blk in blocks(e.ia):
                    Sp[3 * row : 3 * row + 3, 3 * blk : 3 * blk + 3] = 1
                Sp[3 * row : 3 * row + 3, nfree + 3 * n : nfree + 3 * n + 3] = 1
                row += 1
                Sp[3 * row : 3 * row + 3, nfree + 3 * n : nfree + 3 * n + 3] = 1
                row += 1
            for k in right[s]:
                e = inter[k]
                for blk in blocks(e.ib):
                    Sp[3 * row : 3 * row + 3, 3 * blk : 3 * blk + 3] = 1
                row += 1
            if knot_spacing and field_prior:
                npr = len(ks[s]) - 1
                Sp2 = lil_matrix((3 * (r0 + npr), len(x0)), dtype=int)
                Sp2[: 3 * r0] = Sp
                for j in range(npr):
                    for q_ in (j, j + 1):
                        if q_ in idx:
                            Sp2[3 * (r0 + j) : 3 * (r0 + j) + 3, 3 * idx[q_] : 3 * idx[q_] + 3] = 1
                Sp = Sp2
            sol = least_squares(res, x0, jac_sparsity=Sp, max_nfev=local_nfev, x_scale="jac")
            X[s], B, Y = unpack(sol.x)
            if knot_spacing:
                Ck[s] = B
            for n, k in enumerate(owned[s]):
                y[k] = Y[n]
        if (
            gnc_c2
        ):  # owners update the GNC weights of their edges from their own (unweighted) residual
            e2 = np.array(
                [
                    float(np.sum(_scaled(relative(X[e.pa][e.ia], z[k]) - e.z, e.st, e.sr) ** 2))
                    for k, e in enumerate(inter)
                ]
            )  # against the SHARED consensus pose z, not the free local copy y (which just moves to satisfy a wrong edge)
            if mu is None and len(e2) and 2 * e2.max() > gnc_c2:
                mu = gnc_c2 / (2 * e2.max() - gnc_c2)
            if mu is not None:
                lo, hi = mu / (mu + 1) * gnc_c2, (mu + 1) / mu * gnc_c2
                wgt = np.where(
                    e2 <= lo,
                    1.0,
                    np.where(
                        e2 >= hi, 0.0, np.sqrt(gnc_c2 * mu * (mu + 1) / np.maximum(e2, 1e-12)) - mu
                    ),
                )
                mu = min(mu * gnc_rate, 1e6)
        # ---- consensus + dual steps
        z_old = [p.copy() for p in z]
        prim, dual, dz = 0.0, 0.0, 0.0
        pm = []
        rn, sn = [], []  # sigma-normalised primal / dual residuals for the penalty balancing
        for k, e in enumerate(inter):
            xq = X[e.pb][e.ib]
            ya, xb = y[k], xq
            if (
                alpha != 1.0
            ):  # over-relaxation along the geodesic from the previous consensus pose (Boyd et al. 3.4.3)
                ya = compose(z_old[k], se2_exp(alpha * se2_log(relative(z_old[k], y[k]))))
                xb = compose(z_old[k], se2_exp(alpha * se2_log(relative(z_old[k], xq))))
            pa_ = compose(ya, se2_exp(ua[k]))
            pb_ = compose(xb, se2_exp(ub[k]))
            z[k] = midpoint(pa_, pb_)
            ra, rb = se2_log(relative(z[k], ya)), se2_log(relative(z[k], xb))
            ua[k] = ua[k] + ra
            ub[k] = ub[k] + rb
            pm.append(float(np.hypot(*se2_log(relative(y[k], X[e.pb][e.ib]))[:2])))
            prim = max(prim, pm[-1])
            dz = max(dz, float(np.hypot(*se2_log(relative(z_old[k], z[k]))[:2])))
            dual = max(dual, rho * float(np.hypot(*se2_log(relative(z_old[k], z[k]))[:2])))
            rn.append(np.sum(_scaled(se2_log(relative(y[k], X[e.pb][e.ib])), e.st, e.sr) ** 2))
            sn.append(np.sum(_scaled(se2_log(relative(z_old[k], z[k])), e.st, e.sr) ** 2))
        by = 2 * 3 * 4 * len(inter)  # y_e and x_q (3 float32) per edge, per iteration
        hist.append(
            dict(
                primal_m=prim,
                primal_rms_m=float(np.sqrt(np.mean(np.square(pm)))) if pm else 0.0,
                primal_median_m=float(np.median(pm)) if pm else 0.0,
                dual=dual,
                dz_m=dz,
                rho=rho,
                bytes=by,
            )
        )
        if callback is not None:
            callback(it + 1, X, hist)
        if (
            prim < tol and dz < tol and it > 0
        ):  # both: the agents agree AND the consensus variable has stopped moving
            break
        if grow_iters > 0 and it < iters - 1:
            f = min((rho_max / rho_init) ** (1.0 / grow_iters), rho_max / rho)
            if f > 1.0 + 1e-12:
                rho *= f
                ua = [u / f for u in ua]
                ub = [u / f for u in ub]
        elif adapt and it < iters - 1:
            r_n, s_n = float(np.sqrt(np.mean(rn))), rho * float(
                np.sqrt(np.mean(sn))
            )  # Boyd et al. 3.4.1: grow rho if r > mu s, shrink if s > mu r
            f = 1.0
            if r_n > 10 * s_n and rho < rho_max:
                f = 2.0
            elif s_n > 10 * r_n and rho > 1e-3:
                f = 0.5
            if f != 1.0 and 0.0 < rho * f <= rho_max:
                rho *= f
                ua = [u / f for u in ua]
                ub = [u / f for u in ub]
    return X, hist
