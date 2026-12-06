"""Centralised solution of the multi-session problem in the drift-field parametrisation: the optimum the decentralised ADMM must reproduce.

Design: docs/design/riemannian_admm.md
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from core.consensus.drift_field import apply_field, knot_index
from core.consensus.riemannian_admm import _scaled
from core.consensus.trajectory_pgo import relative


def optimise_fields(
    poses,
    odo,
    inter,
    spacing,
    fixed_session=0,
    max_nfev=200,
    return_info=False,
    schedule=(10.0, 3.0, 1.0),
    gnc_c2=16.0,
    field_prior=(10.0, 0.01745),
    return_weights=False,
    placement_prior=(30.0, 0.2618),
    drift_prior=None,
    absolute=None,
    local_field=False,
):
    """poses: list of [n_s, 3] (common frame); odo: per-session [(i, j, z, st, sr)]; inter: [Edge].  -> list of corrected poses [n_s, 3].

    drift_prior=(sigma_xy, sigma_rot): zero-mean Gaussian prior on EVERY knot of EVERY session, no anchor session: the drift that all sessions share (unobservable to the relative edges) is split
    between the sessions instead of being assigned to the anchor session.
    absolute=(fixes, sigma): sparse absolute position fixes [(session, keyframe, xy in an external frame)], noise sigma (m).  The external frame is unrelated to the odometry frame (no calibration),
    so a global SE(2) T (x, y, theta) is estimated jointly (initialised by Kabsch on the fixes).
    local_field: the drift field corrects each keyframe about itself instead of about the world origin (drift_field.apply_field, local=True).
    """
    S = len(poses)
    ks = [knot_index(len(p), spacing) for p in poses]
    off = np.cumsum([0] + [len(k) for k in ks])

    def poses_of(x):
        return [
            apply_field(
                poses[s], ks[s], x[3 * off[s] : 3 * off[s + 1]].reshape(-1, 3), local=local_field
            )
            for s in range(S)
        ]

    n_pp = (S - 1) if (placement_prior and drift_prior is None) else 0
    n_dp = int(off[-1]) if drift_prior else 0
    n_abs = len(absolute[0]) if absolute else 0
    nT = 3 if absolute else 0
    nodo = (
        sum(len(o) for o in odo)
        + (sum(len(k) - 1 for k in ks) if field_prior else 0)
        + n_pp
        + n_dp
        + n_abs
    )  # rows before the inter-session edges: odometry + field prior + placement prior
    w = np.ones(
        len(inter)
    )  # inter-session edge weights (graduated non-convexity, truncated least squares)

    def res(x):
        P = poses_of(x)
        out = []
        for s in range(S):
            for i, j, z, st, sr in odo[s]:
                out.append(_scaled(relative(P[s][i], P[s][j]) - z, st, sr))
        if (
            field_prior
        ):  # weak prior on the increments of the field between neighbouring knots: bounds the drift rate and removes the
            for s in range(
                S
            ):  # unobservable slow global rotation (all inter-session edges are relative) that GNC's many solves wander along
                c = x[3 * off[s] : 3 * off[s + 1]].reshape(-1, 3)
                out.append(
                    (
                        np.diff(c, axis=0)
                        / np.array([field_prior[0], field_prior[0], field_prior[1]])
                    ).ravel()
                )
        if (
            placement_prior
        ):  # a session may be corrected within the tolerance its placement was made with (30 m / 15 deg), no further: with every edge of a
            for s in range(
                S
            ):  # weakly supported chunk rejected nothing anchors its overall placement (its own odometry is invariant to a rigid motion) and it flew 1382 m
                if s != fixed_session and drift_prior is None:
                    out.append(
                        x[3 * off[s] : 3 * off[s] + 3]
                        / np.array([placement_prior[0], placement_prior[0], placement_prior[1]])
                    )
        if drift_prior:
            out.append(
                (
                    x[: 3 * off[-1]].reshape(-1, 3)
                    / np.array([drift_prior[0], drift_prior[0], drift_prior[1]])
                ).ravel()
            )
        if absolute:
            tx, ty, th = x[3 * off[-1] :]
            c, sn = np.cos(th), np.sin(th)
            for ss, ii, g in absolute[0]:
                q = P[ss][ii][:2]
                out.append(
                    np.array(
                        [
                            (c * q[0] - sn * q[1] + tx - g[0]) / absolute[1],
                            (sn * q[0] + c * q[1] + ty - g[1]) / absolute[1],
                            0.0,
                        ]
                    )
                )
        for e, we in zip(inter, w):
            out.append(
                np.sqrt(we) * _scaled(relative(P[e.pa][e.ia], P[e.pb][e.ib]) - e.z, e.st, e.sr)
            )
        return np.concatenate(out)

    def kn(s, node):
        k = ks[s]
        j = min(int(np.searchsorted(k, node, side="right") - 1), len(k) - 2) if len(k) > 1 else 0
        return {off[s] + j, off[s] + min(j + 1, len(k) - 1)}

    nres = (
        sum(len(o) for o in odo)
        + len(inter)
        + (sum(len(k) - 1 for k in ks) if field_prior else 0)
        + n_pp
        + n_abs
        + (int(off[-1]) if drift_prior else 0)
    )
    Sp = lil_matrix((3 * nres, 3 * off[-1] + nT), dtype=int)
    r = 0
    for s in range(S):
        for i, j, *_ in odo[s]:
            for g in kn(s, i) | kn(s, j):
                Sp[3 * r : 3 * r + 3, 3 * g : 3 * g + 3] = 1
            r += 1
    if field_prior:
        for s in range(S):
            for j in range(len(ks[s]) - 1):
                for g in (off[s] + j, off[s] + j + 1):
                    Sp[3 * r : 3 * r + 3, 3 * g : 3 * g + 3] = 1
                r += 1
    if placement_prior and drift_prior is None:
        for s in range(S):
            if s != fixed_session:
                Sp[3 * r : 3 * r + 3, 3 * off[s] : 3 * off[s] + 3] = 1
                r += 1
    if (
        drift_prior
    ):  # one row per knot (the residual is per element; the rows are 3 wide so the first-index block of each knot is used)
        for g in range(int(off[-1])):
            Sp[3 * r : 3 * r + 3, 3 * g : 3 * g + 3] = 1
            r += 1
    if absolute:
        for ss, ii, g_ in absolute[0]:
            for g in kn(ss, ii):
                Sp[3 * r : 3 * r + 3, 3 * g : 3 * g + 3] = 1
            Sp[3 * r : 3 * r + 3, 3 * off[-1] : 3 * off[-1] + 3] = 1
            r += 1
    for e in inter:
        for g in kn(e.pa, e.ia) | kn(e.pb, e.ib):
            Sp[3 * r : 3 * r + 3, 3 * g : 3 * g + 3] = 1
        r += 1
    x0 = np.zeros(3 * off[-1] + nT)
    if absolute:  # Kabsch initialisation of the external frame from the fixes (odometry poses)
        A = np.array([poses[ss][ii][:2] for ss, ii, _ in absolute[0]])
        B = np.array([g for *_, g in absolute[0]])
        ma, mb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
        Rm = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        th0 = np.arctan2(Rm[1, 0], Rm[0, 0])
        x0[3 * off[-1] :] = [*(mb - Rm @ ma), th0]
    free = (
        np.arange(len(x0))
        if drift_prior
        else np.concatenate(
            [np.arange(3 * off[fixed_session] + 3, 3 * off[-1]), 3 * off[-1] + np.arange(nT)]
        ).astype(int)
    )  # the anchor session's first knot stays at 0 (not with a drift prior)

    def r2(xf):
        x = x0.copy()
        x[free] = xf
        return res(x)

    if (
        gnc_c2
    ):  # GNC-TLS (Yang et al. 2020): robust to a large share of wrong edges; c2 = chi2_3(99.9%) in sigma-normalised units
        xf = x0[free]
        sol = least_squares(r2, xf, jac_sparsity=Sp[:, free], max_nfev=max_nfev, x_scale="jac")
        xf = sol.x

        def edge_r2(xv):
            ww = w.copy()
            w[:] = 1.0  # unweighted residuals of the edges
            r = r2(xv)[3 * nodo :].reshape(-1, 3)
            w[:] = ww
            return (r**2).sum(1)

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
                sol = least_squares(
                    r2, xf, jac_sparsity=Sp[:, free], max_nfev=max_nfev, x_scale="jac"
                )
                xf = sol.x
                e2 = edge_r2(xf)
                if np.all((w == 0) | (w == 1)) and _ > 0:
                    break
                mu *= 1.4
        w[:] = (e2 <= gnc_c2).astype(
            float
        )  # final: binary weights, one more solve on the surviving edges
        sol = least_squares(r2, xf, jac_sparsity=Sp[:, free], max_nfev=max_nfev, x_scale="jac")
    elif (
        schedule
    ):  # graduated Huber (scales in sigma units): a wrong edge is linear, not quadratic, in the cost.
        # measured with 5 / 10 / 20 % random wrong edges (loop2 ATE m): plain quadratic 536 / 472 / 526; (30, 10, 3) 51 / 99 / 245; (10, 3, 1) 13.2 / 40.9 / 177 (clean: 13.0)
        xf = x0[free]
        for sc in schedule:
            sol = least_squares(
                r2,
                xf,
                jac_sparsity=Sp[:, free],
                loss="huber",
                f_scale=sc,
                max_nfev=max_nfev,
                x_scale="jac",
            )
            xf = sol.x
    else:
        sol = least_squares(
            r2, x0[free], jac_sparsity=Sp[:, free], max_nfev=max_nfev, x_scale="jac"
        )
    x = x0.copy()
    x[free] = sol.x
    if (
        return_weights
    ):  # poses and the binary GNC weights of the inter-session edges (1 = kept): the "edge audit"
        return poses_of(x), (w > 0.5)
    if (
        return_info
    ):  # sigma-normalised residual vector [3 per edge: odometry edges in order, then inter edges] and its Jacobian
        return poses_of(x), sol.fun, sol.jac.toarray() if hasattr(sol.jac, "toarray") else sol.jac
    return poses_of(x)
