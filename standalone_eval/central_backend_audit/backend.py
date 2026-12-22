from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from core.consensus.drift_field import apply_field, knot_index
from core.consensus.heading_field import integrate, session_increments
from core.consensus.riemannian_admm import _scaled
from core.consensus.trajectory_pgo import relative


def optimise_physical(
    poses,
    inter,
    spacing,
    times,
    physical_prior=True,
    loss="quadratic",
    placement_init=None,
    bias_prior=5e-4,
    rate_prior=1e-3,
    scale_prior=0.3,
    scale_rate_prior=0.03,
    placement_prior=(30.0, 0.2618),
    fixed_session=0,
    gnc_c2=16.0,
    max_nfev=200,
    method="trf",
    return_weights=False,
    return_linearization=False,
):
    sessions = len(poses)
    increments = [session_increments(p, times[s]) for s, p in enumerate(poses)]
    knots = [np.unique(np.r_[np.arange(0, len(p), spacing), len(p) - 1]) for p in poses]
    offsets = np.cumsum([0] + [len(k) for k in knots])
    knot_count = int(offsets[-1])
    if placement_init is None:
        placement_init = [(0.0, 0.0, 0.0) for _ in range(sessions)]
    placement_count = 3 * (sessions - 1)
    off_scale = knot_count
    off_placement = 2 * knot_count
    weights = np.ones(len(inter))

    def unpack(x):
        bias = [x[offsets[s] : offsets[s + 1]] for s in range(sessions)]
        scale = [x[off_scale + offsets[s] : off_scale + offsets[s + 1]] for s in range(sessions)]
        placement = []
        j = 0
        for s in range(sessions):
            if s == fixed_session:
                placement.append(np.asarray(placement_init[s], dtype=float))
            else:
                placement.append(
                    x[off_placement + 3 * j : off_placement + 3 * j + 3]
                    + np.asarray(placement_init[s], dtype=float)
                )
                j += 1
        return bias, scale, placement

    def poses_of(x):
        bias, scale, placement = unpack(x)
        return [
            integrate(
                *increments[s][:3],
                increments[s][3],
                increments[s][4],
                knots[s],
                bias[s],
                placement[s],
                s_knots=scale[s],
            )
            for s in range(sessions)
        ]

    rate_bias_count = sum(max(0, len(k) - 1) for k in knots)
    prior_count = 2 * rate_bias_count + 2 * knot_count if physical_prior else 0
    nodo = prior_count + placement_count

    def residual(x):
        corrected = poses_of(x)
        bias, scale, _ = unpack(x)
        out = []
        if physical_prior:
            for values in bias:
                out.append(np.diff(values) / rate_prior)
            out.append(np.concatenate(bias) / bias_prior)
            for values in scale:
                out.append(np.diff(values) / scale_rate_prior)
            out.append(np.concatenate(scale) / scale_prior)
        j = 0
        for s in range(sessions):
            if s == fixed_session:
                continue
            out.append(
                np.array(
                    [
                        x[off_placement + 3 * j] / placement_prior[0],
                        x[off_placement + 3 * j + 1] / placement_prior[0],
                        x[off_placement + 3 * j + 2] / placement_prior[1],
                    ]
                )
            )
            j += 1
        for edge, weight in zip(inter, weights):
            r = relative(
                corrected[edge.pa][edge.ia], corrected[edge.pb][edge.ib]
            ) - edge.z
            out.append(np.sqrt(weight) * _scaled(r, edge.st, edge.sr))
        return np.concatenate(out)

    def edge_r2(x):
        saved = weights.copy()
        weights[:] = 1.0
        r = residual(x)[nodo:].reshape(-1, 3)
        weights[:] = saved
        return (r**2).sum(axis=1)

    x0 = np.zeros(2 * knot_count + placement_count)
    started = time.time()
    if loss == "gnc":
        solution = least_squares(residual, x0, max_nfev=max_nfev, x_scale="jac", method=method)
        xf = solution.x
        e2 = edge_r2(xf)
        if len(e2) and 2 * e2.max() > gnc_c2:
            mu = gnc_c2 / (2 * e2.max() - gnc_c2)
            for iteration in range(60):
                lo = mu / (mu + 1) * gnc_c2
                hi = (mu + 1) / mu * gnc_c2
                weights[:] = np.where(
                    e2 <= lo,
                    1.0,
                    np.where(
                        e2 >= hi,
                        0.0,
                        np.sqrt(gnc_c2 * mu * (mu + 1) / np.maximum(e2, 1e-12)) - mu,
                    ),
                )
                solution = least_squares(residual, xf, max_nfev=max_nfev, x_scale="jac", method=method)
                xf = solution.x
                e2 = edge_r2(xf)
                if np.all((weights == 0) | (weights == 1)) and iteration > 0:
                    break
                mu *= 1.4
        weights[:] = (e2 <= gnc_c2).astype(float)
        solution = least_squares(residual, xf, max_nfev=max_nfev, x_scale="jac", method=method)
    else:
        schedule = (10.0, 3.0, 1.0) if loss == "huber" else (None,)
        if loss not in ("huber", "quadratic"):
            raise ValueError(loss)
        xf = x0
        for scale in schedule:
            solution = least_squares(
                residual,
                xf,
                method=method,
                loss="huber" if scale is not None else "linear",
                f_scale=scale if scale is not None else 1.0,
                max_nfev=max_nfev,
                x_scale="jac",
            )
            xf = solution.x
    solution = least_squares(
        residual,
        solution.x,
        method=method,
        loss="huber" if loss == "huber" else "linear",
        f_scale=1.0,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-10,
        max_nfev=600,
        x_scale="jac",
    )
    bias, scale, placement = unpack(solution.x)
    info = {
        "success": bool(solution.success),
        "status": int(solution.status),
        "message": str(solution.message),
        "nfev": int(solution.nfev),
        "cost": float(solution.cost),
        "optimality": float(solution.optimality),
        "relative_optimality": float(solution.optimality / max(1.0, solution.cost)),
        "elapsed_s": time.time() - started,
        "bias_rad_s": [values.tolist() for values in bias],
        "scale_delta": [values.tolist() for values in scale],
        "placement": [values.tolist() for values in placement],
        "parameter_count": int(len(solution.x)),
        "residual_count": int(len(solution.fun)),
        "prior_count": int(prior_count),
        "nodo": int(nodo),
        "kept_edges": int((weights > 0.5).sum()),
    }
    if return_linearization:
        info["linearization"] = (solution.x, solution.fun, solution.jac)
    if return_weights:
        return poses_of(solution.x), weights > 0.5, info
    return poses_of(solution.x), info


def optimise_generic(
    poses,
    odometry,
    inter,
    spacing,
    local_field=False,
    field_prior=(10.0, 0.01745),
    loss="quadratic",
    fixed_session=0,
    placement_prior=(30.0, 0.2618),
    gnc_c2=16.0,
    max_nfev=200,
    x_scale="jac",
    gauge_weight=0.0,
    polish=True,
    method="trf",
    return_weights=False,
):
    sessions = len(poses)
    knots = [knot_index(len(p), spacing) for p in poses]
    offsets = np.cumsum([0] + [len(k) for k in knots])
    placement_rows = sessions - 1
    weights = np.ones(len(inter))

    def poses_of(x):
        return [
            apply_field(
                poses[s],
                knots[s],
                x[3 * offsets[s] : 3 * offsets[s + 1]].reshape(-1, 3),
                local=local_field,
            )
            for s in range(sessions)
        ]

    odometry_rows = sum(len(o) for o in odometry)
    field_rows = sum(len(k) - 1 for k in knots) if field_prior else 0
    gauge_rows = int(offsets[-1]) if gauge_weight else 0
    nodo = odometry_rows + field_rows + placement_rows + gauge_rows

    def residual(x):
        corrected = poses_of(x)
        out = []
        for s in range(sessions):
            for i, j, z, st, sr in odometry[s]:
                out.append(_scaled(relative(corrected[s][i], corrected[s][j]) - z, st, sr))
        if field_prior:
            for s in range(sessions):
                correction = x[3 * offsets[s] : 3 * offsets[s + 1]].reshape(-1, 3)
                out.append(
                    (
                        np.diff(correction, axis=0)
                        / np.array([field_prior[0], field_prior[0], field_prior[1]])
                    ).ravel()
                )
        for s in range(sessions):
            if s != fixed_session:
                out.append(
                    x[3 * offsets[s] : 3 * offsets[s] + 3]
                    / np.array([placement_prior[0], placement_prior[0], placement_prior[1]])
                )
        if gauge_weight:
            out.append(gauge_weight * x.ravel())
        for edge, weight in zip(inter, weights):
            r = relative(corrected[edge.pa][edge.ia], corrected[edge.pb][edge.ib]) - edge.z
            out.append(np.sqrt(weight) * _scaled(r, edge.st, edge.sr))
        return np.concatenate(out)

    def knot_nodes(s, node):
        k = knots[s]
        j = (
            min(int(np.searchsorted(k, node, side="right") - 1), len(k) - 2)
            if len(k) > 1
            else 0
        )
        return {offsets[s] + j, offsets[s] + min(j + 1, len(k) - 1)}

    residual_rows = odometry_rows + field_rows + placement_rows + gauge_rows + len(inter)
    sparsity = lil_matrix((3 * residual_rows, 3 * offsets[-1]), dtype=int)
    row = 0
    for s in range(sessions):
        for i, j, *_ in odometry[s]:
            for g in knot_nodes(s, i) | knot_nodes(s, j):
                sparsity[3 * row : 3 * row + 3, 3 * g : 3 * g + 3] = 1
            row += 1
    if field_prior:
        for s in range(sessions):
            for j in range(len(knots[s]) - 1):
                for g in (offsets[s] + j, offsets[s] + j + 1):
                    sparsity[3 * row : 3 * row + 3, 3 * g : 3 * g + 3] = 1
                row += 1
    for s in range(sessions):
        if s != fixed_session:
            sparsity[3 * row : 3 * row + 3, 3 * offsets[s] : 3 * offsets[s] + 3] = 1
            row += 1
    if gauge_weight:
        for g in range(int(offsets[-1])):
            sparsity[3 * row : 3 * row + 3, 3 * g : 3 * g + 3] = 1
            row += 1
    for edge in inter:
        for g in knot_nodes(edge.pa, edge.ia) | knot_nodes(edge.pb, edge.ib):
            sparsity[3 * row : 3 * row + 3, 3 * g : 3 * g + 3] = 1
        row += 1
    free = np.concatenate(
        [np.arange(3 * offsets[fixed_session] + 3, 3 * offsets[-1])]
    ).astype(int)
    sparsity = sparsity[:, free]

    def reduced_residual(x_free):
        x = np.zeros(3 * offsets[-1])
        x[free] = x_free
        return residual(x)

    def solve(x, robust_loss="linear", f_scale=1.0, strict=False):
        tolerances = (
            {"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-10, "max_nfev": 600}
            if strict
            else {"max_nfev": max_nfev}
        )
        return least_squares(
            reduced_residual,
            x,
            jac_sparsity=sparsity if method == "trf" else None,
            method=method,
            loss=robust_loss,
            f_scale=f_scale,
            x_scale=x_scale,
            **tolerances,
        )

    started = time.time()
    irls_converged = False
    irls_step = None
    total_nfev = 0
    irls_history = []
    if loss == "huber" and method == "irls":
        xf = np.zeros(len(free))
        for scale_value in (10.0, 3.0, 1.0):
            irls_converged = False
            for outer_iteration in range(100):
                raw = reduced_residual(xf)
                irls_weights = np.sqrt(
                    np.minimum(1.0, scale_value / np.maximum(np.abs(raw), 1e-12))
                )

                def weighted_residual(x_free, fixed_weights=irls_weights):
                    return fixed_weights * reduced_residual(x_free)

                solution = least_squares(
                    weighted_residual,
                    xf,
                    method="lm",
                    ftol=1e-10,
                    xtol=1e-10,
                    gtol=1e-8,
                    max_nfev=100,
                    x_scale="jac",
                )
                total_nfev += solution.nfev
                irls_step = float(np.max(np.abs(solution.x - xf)))
                irls_history.append(
                    {
                        "scale": scale_value,
                        "outer_iteration": outer_iteration + 1,
                        "max_step": irls_step,
                        "cost": float(solution.cost),
                    }
                )
                xf = solution.x
                if irls_step < 1e-6:
                    irls_converged = True
                    break
    elif loss == "gnc":
        solution = solve(np.zeros(len(free)))
        xf = solution.x

        def edge_r2(x_free):
            saved = weights.copy()
            weights[:] = 1.0
            r = reduced_residual(x_free)[3 * nodo :].reshape(-1, 3)
            weights[:] = saved
            return (r**2).sum(axis=1)

        e2 = edge_r2(xf)
        if len(e2) and 2 * e2.max() > gnc_c2:
            mu = gnc_c2 / (2 * e2.max() - gnc_c2)
            for iteration in range(60):
                lo = mu / (mu + 1) * gnc_c2
                hi = (mu + 1) / mu * gnc_c2
                weights[:] = np.where(
                    e2 <= lo,
                    1.0,
                    np.where(
                        e2 >= hi,
                        0.0,
                        np.sqrt(gnc_c2 * mu * (mu + 1) / np.maximum(e2, 1e-12)) - mu,
                    ),
                )
                solution = solve(xf)
                xf = solution.x
                e2 = edge_r2(xf)
                if np.all((weights == 0) | (weights == 1)) and iteration > 0:
                    break
                mu *= 1.4
        weights[:] = (e2 <= gnc_c2).astype(float)
        solution = solve(xf)
    else:
        schedule = (10.0, 3.0, 1.0) if loss == "huber" else (None,)
        if loss not in ("huber", "quadratic"):
            raise ValueError(loss)
        xf = np.zeros(len(free))
        for scale in schedule:
            solution = solve(xf, "huber" if scale is not None else "linear", scale or 1.0)
            xf = solution.x
    if polish and method != "irls":
        solution = solve(
            solution.x,
            "huber" if loss == "huber" else "linear",
            1.0,
            strict=True,
        )
    x = np.zeros(3 * offsets[-1])
    x[free] = solution.x
    info = {
        "success": bool(solution.success and (method != "irls" or irls_converged)),
        "status": int(solution.status),
        "message": str(solution.message),
        "nfev": int(total_nfev if method == "irls" else solution.nfev),
        "cost": float(solution.cost),
        "optimality": float(solution.optimality),
        "relative_optimality": float(solution.optimality / max(1.0, solution.cost)),
        "elapsed_s": time.time() - started,
        "parameter_count": int(len(solution.x)),
        "residual_count": int(len(solution.fun)),
        "prior_count": int(field_rows + gauge_rows),
        "gauge_weight": float(gauge_weight),
        "irls_max_step": irls_step,
        "irls_history": irls_history,
        "kept_edges": int((weights > 0.5).sum()),
    }
    if return_weights:
        return poses_of(x), weights > 0.5, info
    return poses_of(x), info
