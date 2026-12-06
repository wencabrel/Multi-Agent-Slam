"""Reference-free estimation of the reliability of the edge classes in the multi-session graph (Phase 6).

Design: docs/design/riemannian_admm.md

Helmert-type variance components: solve with the current sigmas, then for each class c (odometry / same-direction inter-session / opposite-direction inter-session,
translation and rotation separately) scale sigma_c by sqrt( sum r_i^2 / sum (1 - h_ii) ) over the residuals of the class, with h the leverage of the (sigma-normalised)
Gauss-Newton problem; repeat until the scales are 1.  Only the residuals of the graph are used: no reference, no calibration pair.
"""

from __future__ import annotations

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.riemannian_admm import Edge


def estimate(poses, odo, inter_edges, spacing, sig0, iters=15, tol=1e-3):
    """sig0 = dict(odo=(t, r), same=(t, r), opp=(t, r)) initial sigmas [m, rad].  inter_edges: [(pa, ia, pb, ib, z)].
    -> (sigmas dict, fused poses, history)."""
    sig = {k: list(v) for k, v in sig0.items()}
    cls = ["opp" if abs(e[4][2]) > np.pi / 2 else "same" for e in inter_edges]
    hist = []
    for it in range(iters):
        odo_s = [[(i, j, z, sig["odo"][0], sig["odo"][1]) for (i, j, z, *_r) in o] for o in odo]
        inter = [
            Edge(pa, ia, pb, ib, z, sig[c][0], sig[c][1])
            for (pa, ia, pb, ib, z), c in zip(inter_edges, cls)
        ]
        P, r, J = optimise_fields(
            poses,
            odo_s,
            inter,
            spacing,
            return_info=True,
            gnc_c2=None,
            schedule=None,
            field_prior=None,
            placement_prior=None,
        )
        nodo = sum(len(o) for o in odo)
        # classes of the residual triples
        lab = ["odo"] * nodo + cls
        lab = np.array(lab)
        JtJinv = np.linalg.pinv(J.T @ J)
        h = np.einsum("ij,jk,ik->i", J, JtJinv, J)
        r = r.reshape(-1, 3)
        h = h.reshape(-1, 3)
        change = 0.0
        for c in ("odo", "same", "opp"):
            m = lab == c
            if not m.any():
                continue
            red_t = (1 - h[m][:, :2]).sum()
            red_r = (1 - h[m][:, 2]).sum()
            if red_t > 1.0 and red_r > 1.0:
                st = np.sqrt((r[m][:, :2] ** 2).sum() / red_t)
                sr = np.sqrt((r[m][:, 2] ** 2).sum() / red_r)
                sig[c][0] *= st
                sig[c][1] *= sr
                change = max(change, abs(np.log(st)), abs(np.log(sr)))
        hist.append(
            {k: (round(v[0], 4), round(float(np.degrees(v[1])), 4)) for k, v in sig.items()}
            | {"max_log_scale": round(float(change), 4)}
        )
        if change < tol:
            break
    odo_s = [[(i, j, z, sig["odo"][0], sig["odo"][1]) for (i, j, z, *_r) in o] for o in odo]
    inter = [
        Edge(pa, ia, pb, ib, z, sig[c][0], sig[c][1])
        for (pa, ia, pb, ib, z), c in zip(inter_edges, cls)
    ]
    return (
        sig,
        optimise_fields(
            poses,
            odo_s,
            inter,
            spacing,
            gnc_c2=None,
            schedule=None,
            field_prior=None,
            placement_prior=None,
        ),
        hist,
    )
