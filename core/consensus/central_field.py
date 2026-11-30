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


def optimise_fields(poses, odo, inter, spacing, fixed_session=0, max_nfev=200, return_info=False, schedule=(10.0, 3.0, 1.0)):
    """poses: list of [n_s, 3] (common frame); odo: per-session [(i, j, z, st, sr)]; inter: [Edge].  -> list of corrected poses [n_s, 3]."""
    S = len(poses)
    ks = [knot_index(len(p), spacing) for p in poses]
    off = np.cumsum([0] + [len(k) for k in ks])

    def poses_of(x):
        return [apply_field(poses[s], ks[s], x[3 * off[s] : 3 * off[s + 1]].reshape(-1, 3)) for s in range(S)]

    def res(x):
        P = poses_of(x)
        out = []
        for s in range(S):
            for i, j, z, st, sr in odo[s]:
                out.append(_scaled(relative(P[s][i], P[s][j]) - z, st, sr))
        for e in inter:
            out.append(_scaled(relative(P[e.pa][e.ia], P[e.pb][e.ib]) - e.z, e.st, e.sr))
        return np.concatenate(out)

    def kn(s, node):
        k = ks[s]
        j = min(int(np.searchsorted(k, node, side="right") - 1), len(k) - 2) if len(k) > 1 else 0
        return {off[s] + j, off[s] + min(j + 1, len(k) - 1)}

    nres = sum(len(o) for o in odo) + len(inter)
    Sp = lil_matrix((3 * nres, 3 * off[-1]), dtype=int)
    r = 0
    for s in range(S):
        for i, j, *_ in odo[s]:
            for g in kn(s, i) | kn(s, j):
                Sp[3 * r : 3 * r + 3, 3 * g : 3 * g + 3] = 1
            r += 1
    for e in inter:
        for g in kn(e.pa, e.ia) | kn(e.pb, e.ib):
            Sp[3 * r : 3 * r + 3, 3 * g : 3 * g + 3] = 1
        r += 1
    x0 = np.zeros(3 * off[-1])
    free = np.arange(3 * off[fixed_session] + 3, len(x0))          # the anchor session's first knot stays at 0
    def r2(xf):
        x = x0.copy()
        x[free] = xf
        return res(x)
    if schedule:                                       # graduated Huber (scales in sigma units): a wrong edge is linear, not quadratic, in the cost.
        # measured with 5 / 10 / 20 % random wrong edges (loop2 ATE m): plain quadratic 536 / 472 / 526; (30, 10, 3) 51 / 99 / 245; (10, 3, 1) 13.2 / 40.9 / 177 (clean: 13.0)
        xf = x0[free]
        for sc in schedule:
            sol = least_squares(r2, xf, jac_sparsity=Sp[:, free], loss="huber", f_scale=sc, max_nfev=max_nfev, x_scale="jac")
            xf = sol.x
    else:
        sol = least_squares(r2, x0[free], jac_sparsity=Sp[:, free], max_nfev=max_nfev, x_scale="jac")
    x = x0.copy()
    x[free] = sol.x
    if return_info:                                    # sigma-normalised residual vector [3 per edge: odometry edges in order, then inter edges] and its Jacobian
        return poses_of(x), sol.fun, sol.jac.toarray() if hasattr(sol.jac, "toarray") else sol.jac
    return poses_of(x)
