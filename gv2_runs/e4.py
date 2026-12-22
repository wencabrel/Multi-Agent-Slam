"""E4 identifiability from E1's J_final (SNAIL, NTU) + per-knot route statistics incl. the frozen Super4DR pairs."""

import json
import csv
import glob
import numpy as np
from common import REPO, load, meta, run_dir


def latest(exp):
    return sorted(glob.glob(str(REPO / f"gv2_runs/runs/{exp}/*")))[-1]


def spectrum(J, ncols_blocks, label):
    s_, sv, Vt = np.linalg.svd(J, full_matrices=False)  # rows >= cols
    smax = sv[0]
    out = dict(
        label=label,
        shape=list(J.shape),
        sigma_max=float(smax),
        sigma_min=float(sv[-1]),
        cond=float(smax / max(sv[-1], 1e-300)),
        singular_values=sv.tolist(),
    )
    nb, ns, npl = ncols_blocks
    for thr in (1e-3, 1e-4, 1e-5, 1e-6, 1e-8):
        out[f"n_below_{thr:g}"] = int((sv < thr * smax).sum())
    idx = np.nonzero(sv < 1e-6 * smax)[0]
    # also report the 12 smallest
    k = max(len(idx), 0)
    sm = np.argsort(sv)[:12]
    vecs = []
    for i in sm:
        v = Vt[i]
        e = v**2
        vecs.append(
            dict(
                index=int(i),
                sigma=float(sv[i]),
                rel=float(sv[i] / smax),
                mass_bias=float(e[:nb].sum()),
                mass_scale=float(e[nb : nb + ns].sum()),
                mass_placement=float(e[nb + ns :].sum()),
                below_1e6=bool(sv[i] < 1e-6 * smax),
            )
        )
    out["near_null"] = vecs
    if k:
        e = (Vt[idx] ** 2).sum(0)
        out["near_null_total_mass"] = dict(
            bias=float(e[:nb].sum() / k),
            scale=float(e[nb : nb + ns].sum() / k),
            placement=float(e[nb + ns :].sum() / k),
            n=k,
        )
    return out


def knot_stats(poses, edges_ab, knots, kept=None):
    """per session & knot: support = keyframes strictly between the neighbouring knots (hat-function support); edge coverage = #inter-session edges with an endpoint there"""
    from core.consensus.heading_field import session_increments

    rows = []
    for s, p in enumerate(poses):
        _, dpsi, _, _, _ = session_increments(p, None)
        yaw = np.unwrap(p[:, 2])
        kk = knots[s]
        for j, k in enumerate(kk):
            lo = kk[j - 1] if j > 0 else 0
            hi = kk[j + 1] if j + 1 < len(kk) else len(p) - 1
            sup = np.arange(lo, hi + 1)
            sd = dpsi[np.clip(sup[sup < len(dpsi)], 0, len(dpsi) - 1)]
            cv_dpsi = 1 - np.hypot(np.cos(sd).mean(), np.sin(sd).mean())
            cv_yaw = 1 - np.hypot(np.cos(yaw[sup]).mean(), np.sin(yaw[sup]).mean())

            def touch(E, s=s, lo=lo, hi=hi):
                return int(
                    sum(
                        ((e[0] == s and lo <= e[1] <= hi) or (e[2] == s and lo <= e[3] <= hi))
                        for e in E
                    )
                )

            rows.append(
                dict(
                    session=s,
                    knot=int(j),
                    keyframe=int(k),
                    support_lo=int(lo),
                    support_hi=int(hi),
                    n_support=len(sup),
                    circ_var_dpsi=float(cv_dpsi),
                    circ_var_yaw=float(cv_yaw),
                    edges_touching=touch(edges_ab),
                    edges_touching_kept=(
                        touch([e for e, w in zip(edges_ab, kept) if w])
                        if kept is not None
                        else None
                    ),
                )
            )
    return rows


if __name__ == "__main__":
    out = run_dir("E4")
    result = {}
    allrows = []
    for ds in ("snail", "ntu"):
        d = latest(f"E1/{ds}")
        z = np.load(d + "/J_final.npz")
        J = z["J"]
        nK = J.shape[1] - 0  # all columns
        kn = np.load(d + "/b_s_knots.npz")
        nk = [len(kn[f"knots_{i}"]) for i in range(3)]
        nK = sum(nk)
        npl = J.shape[1] - 2 * nK
        blocks = (nK, nK, npl)
        nprior = int(
            z["n_rate_b"]
            + z["n_bias"]
            + z["n_rate_s"]
            + z["n_scale"]
            + z["n_placement"]
            + z["n_anchor"]
        )
        result[ds] = dict(
            full=spectrum(J, blocks, "prior-augmented"),
            edges_only=spectrum(J[nprior:], blocks, "edges only (prior rows deleted)"),
            n_prior_rows=nprior,
        )
        print(
            ds,
            {k: result[ds]["full"][k] for k in ("cond", "n_below_1e-06")},
            {k: result[ds]["edges_only"][k] for k in ("cond", "n_below_1e-06")},
            flush=True,
        )
        D = load(ds)
        E = [(e.pa, e.ia, e.pb, e.ib) for e in D["E"]]
        w = np.load(d + "/edge_weights.npz")["w"] > 0.5
        kn_list = [kn[f"knots_{i}"] for i in range(3)]
        for r in knot_stats(D["P"], E, kn_list, w):
            allrows.append(dict(dataset=ds, pair="all", **r))
    from e3_frozen import load_pairs
    from core.consensus.heading_field import _knots

    for pr in load_pairs():
        E = [tuple(e[:4]) for e in pr["selected"]]
        for r in knot_stats(pr["poses"], E, [_knots(len(p), 50) for p in pr["poses"]]):
            allrows.append(dict(dataset="superdr_frozen", pair="/".join(pr["pair"]), **r))
    with (out / "per_knot_stats.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(allrows[0].keys()))
        wr.writeheader()
        [wr.writerow(r) for r in allrows]
    summ = {}
    for key in sorted({(r["dataset"], r["pair"]) for r in allrows}):
        rr = [r for r in allrows if (r["dataset"], r["pair"]) == key]
        ed = np.array([r["edges_touching"] for r in rr])
        summ["|".join(key)] = dict(
            n_knots=len(rr),
            edges_per_knot_mean=float(ed.mean()),
            edges_per_knot_median=float(np.median(ed)),
            edges_per_knot_min=int(ed.min()),
            frac_knots_zero_edges=float((ed == 0).mean()),
            frac_knots_lt3=float((ed < 3).mean()),
            circ_var_yaw_mean=float(np.mean([r["circ_var_yaw"] for r in rr])),
            circ_var_dpsi_mean=float(np.mean([r["circ_var_dpsi"] for r in rr])),
        )
    result["route_stats_summary"] = summ
    (out / "identifiability.json").write_text(json.dumps(result, indent=2, default=float))
    (out / "meta.json").write_text(json.dumps(meta(), indent=2))
    print(json.dumps(summ, indent=1))
