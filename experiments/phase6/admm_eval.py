"""Phase 6: decentralised Riemannian ADMM on the three-session NTU graph vs the centralised solution (reference only for ATE).

Same constraints, sigmas and initialisation as three_session_pgo_eval.py (class-dependent inter-session sigma by the fitted heading).  Compared with the centralised
quadratic optimum of the same cost: iterations until the primal residual < tol, objective gap, RMS position difference, ATE per session, bytes exchanged.

usage: PYTHONPATH=. python experiments/phase6/admm_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache> --rho 1 --rho-max 100 --tol 1e-3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.riemannian_admm import Edge, admm, objective
from core.consensus.trajectory_pgo import compose, inverse, optimise, relative

spec = importlib.util.spec_from_file_location("multisession_pgo_eval", Path(__file__).resolve().parent / "multisession_pgo_eval.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
NAMES = ("loop1", "loop2", "loop3")


def build(repo, variant, cache, class_sigmas, odo_sigmas, cons_fn=None):
    S = {n: m.load_session(repo, n) for n in NAMES}
    st_o, sr_o = odo_sigmas[0], np.radians(odo_sigmas[1])
    off, o = {}, 0
    for n in NAMES:
        off[n] = o
        o += len(S[n]["pose"])
    inter = []                                                       # (session idx a, node, session idx b, node, z, st, sr, score)
    for ia, A in enumerate(NAMES):
        for ib, B in enumerate(NAMES):
            if A == B:
                continue
            for q, k, z, s in (cons_fn(A, B) if cons_fn else m.constraints(repo, variant, cache, A, B, S[A], S[B], None)):
                opp = abs(z[2]) > np.pi / 2
                st, sr = (class_sigmas[2], np.radians(class_sigmas[3])) if opp else (class_sigmas[0], np.radians(class_sigmas[1]))
                inter.append((ib, k, ia, q, z, st, sr, s))           # edge: pose of A's q in B's k frame -> owner B (first node k)
    P = [S[n]["pose"].copy() for n in NAMES]
    odo = [[(k, k + 1, relative(S[n]["pose"][k], S[n]["pose"][k + 1]), st_o, sr_o) for k in range(len(S[n]["pose"]) - 1)] for n in NAMES]
    # initialise sessions 1, 2 in loop1's frame by CONSENSUS: every edge between the session and the placed ones proposes a rigid offset; the offset that most
    # other edges agree with (inlier tolerance 30 m / 15 deg, loose because the odometry drifts over hundreds of metres) is taken.  A single best-scoring edge
    # fails when it is wrong (loop1 ATE 1091 m).
    placed = {0}
    for s_ in (1, 2):
        cur, tgt = [], []
        for e in inter:
            if e[0] == s_ and e[2] in placed:                          # s_ owns the edge: its node e[1] relates to the placed node e[3] by z
                cur.append(P[s_][e[1]])
                tgt.append(compose(P[e[2]][e[3]], inverse(e[4])))
            elif e[2] == s_ and e[0] in placed:                        # the placed session owns it: s_'s node e[3] is at compose(placed node, z)
                cur.append(P[s_][e[3]])
                tgt.append(compose(P[e[0]][e[1]], e[4]))
        cur, tgt = np.array(cur), np.array(tgt)
        dth = (tgt[:, 2] - cur[:, 2] + np.pi) % (2 * np.pi) - np.pi                       # candidate i: rotate by dth[i], translate so cur[i] -> tgt[i]
        c, sn = np.cos(dth), np.sin(dth)
        t = tgt[:, :2] - np.stack([c * cur[:, 0] - sn * cur[:, 1], sn * cur[:, 0] + c * cur[:, 1]], 1)
        best, best_n = 0, -1
        for i in range(len(cur)):
            mx = c[i] * cur[:, 0] - sn[i] * cur[:, 1] + t[i, 0]
            my = sn[i] * cur[:, 0] + c[i] * cur[:, 1] + t[i, 1]
            ok = (np.hypot(mx - tgt[:, 0], my - tgt[:, 1]) < 30.0) & (np.abs((cur[:, 2] + dth[i] - tgt[:, 2] + np.pi) % (2 * np.pi) - np.pi) < np.radians(15))
            if ok.sum() > best_n:
                best, best_n = i, int(ok.sum())
        R_ = np.array([[c[best], -sn[best]], [sn[best], c[best]]])
        P[s_] = P[s_].copy()
        P[s_][:, :2] = P[s_][:, :2] @ R_.T + t[best]
        P[s_][:, 2] = (P[s_][:, 2] + dth[best] + np.pi) % (2 * np.pi) - np.pi
        placed.add(s_)
    return S, P, odo, [Edge(e[0], e[1], e[2], e[3], e[4], e[5], e[6]) for e in inter]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--rho-max", type=float, default=100.0)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--local-nfev", type=int, default=8)
    ap.add_argument("--no-adapt", action="store_true")
    ap.add_argument("--audit", action="store_true", help="one-shot edge audit (centralised GNC on the compact problem), then the ADMM on the kept edges only")
    ap.add_argument("--gnc", action="store_true", help="robust: owner-computed GNC-TLS edge weights")
    ap.add_argument("--wrong", type=float, default=0.0, help="fraction of inter-session edges whose database node is replaced by a random one (stress test)")
    ap.add_argument("--ate-trace", action="store_true", help="ATE per session and cumulative consensus bytes at selected iterations")
    ap.add_argument("--alpha", type=float, default=1.0, help="over-relaxation factor")
    ap.add_argument("--knots", type=int, default=0, help="drift-field knot spacing in keyframes (0: one free pose per keyframe)")
    ap.add_argument("--grow-iters", type=int, default=0, help="rho grows geometrically from --rho to --rho-max over this many iterations (0: residual balancing)")
    a = ap.parse_args()
    repo = a.repo.resolve()
    S, P0, odo, inter = build(repo, a.variant, a.cache, (3.08, 1.43, 6.05, 2.39), (0.141, 0.578))
    names = NAMES
    audit_bytes = 0
    if a.wrong > 0:
        rng_ = np.random.default_rng(0)
        for e in inter:
            if rng_.random() < a.wrong:
                e.ib = int(rng_.integers(0, len(P0[e.pb])))
    n_all = len(inter)
    if a.audit:
        _, keep = optimise_fields(P0, odo, inter, a.knots, return_weights=True)
        audit_bytes = sum(len(p) for p in P0) * 12 + n_all * 20
        inter = [e for e, kp in zip(inter, keep) if kp]
    # centralised quadratic optimum of the same cost
    off, o = [], 0
    for p in P0:
        off.append(o)
        o += len(p)
    edges = [(off[s] + i, off[s] + j, z, st, sr) for s in range(3) for (i, j, z, st, sr) in odo[s]] + [(off[e.pa] + e.ia, off[e.pb] + e.ib, e.z, e.st, e.sr) for e in inter]
    t0 = time.time()
    if a.knots:
        robust = a.gnc or a.audit                                      # the reference solves the same cost the ADMM does (quadratic on the kept edges + field prior)
        Cs = optimise_fields(P0, odo, inter, a.knots, gnc_c2=16.0 if a.gnc else None, schedule=None if robust else (10.0, 3.0, 1.0), field_prior=(10.0, 0.01745) if robust else None)                  # same parametrisation: the optimum the ADMM must reproduce
    else:
        C = optimise(np.vstack(P0), edges, schedule=(1e6,), max_nfev=300)
        Cs = [C[off[s] : off[s] + len(P0[s])] for s in range(3)]
    t_c = time.time() - t0
    trace = []
    def cb(it, X_, hist_):
        if a.ate_trace and it in (1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200):
            trace.append({"iteration": it, "cumulative_MB": round(sum(h["bytes"] for h in hist_) / 1e6, 3), "ate_m": ate(X_), "primal_max_m": round(hist_[-1]["primal_m"], 4)})
    ate = lambda Ps: {n: round(float(m.ate_of(S[n], Ps[i])), 2) for i, n in enumerate(names)}
    t0 = time.time()
    X, hist = admm(P0, odo, inter, rho=a.rho, rho_max=a.rho_max, iters=a.iters, tol=a.tol, local_nfev=a.local_nfev, adapt=not a.no_adapt, grow_iters=a.grow_iters, knot_spacing=a.knots or None, alpha=a.alpha, callback=cb, gnc_c2=16.0 if a.gnc else None)
    t_a = time.time() - t0
    jc, ja, j0 = objective(Cs, odo, inter), objective(X, odo, inter), objective(P0, odo, inter)
    diff = np.concatenate([np.linalg.norm(X[s][:, :2] - Cs[s][:, :2], axis=1) for s in range(3)])
    k = next((i for i, h in enumerate(hist) if h["primal_m"] < a.tol and h["dz_m"] < a.tol), None)
    dur = [S[n]["t"][-1] - S[n]["t"][0] for n in names]
    tot_bytes = sum(h["bytes"] for h in hist)
    print(json.dumps({"edges_inter": len(inter), "edges_before_audit": n_all, "audit_bytes": audit_bytes, "rho": a.rho, "rho_max": a.rho_max, "tol": a.tol, "iterations_run": len(hist), "iterations_to_tol": None if k is None else k + 1,
                      "primal_residual_m_last": {"max": hist[-1]["primal_m"], "rms": hist[-1]["primal_rms_m"], "median": hist[-1]["primal_median_m"]}, "dz_m_last": hist[-1]["dz_m"], "primal_residual_m_first": hist[0]["primal_m"], "primal_max_every_10": [round(h["primal_m"], 4) for h in hist][::10],
                      "objective": {"initial": round(j0, 1), "centralised_optimum": round(jc, 1), "admm": round(ja, 1), "admm_over_centralised": round(ja / jc, 4)},
                      "position_difference_to_centralised_m": {"median": round(float(np.median(diff)), 3), "p95": round(float(np.percentile(diff, 95)), 3), "max": round(float(diff.max()), 3)},
                      "ate_m": {"odometry": ate(P0), "centralised": ate(Cs), "admm": ate(X)},
                      "consensus_bytes_total": int(tot_bytes), "consensus_bytes_per_s_per_session": [round(tot_bytes / 3 / d, 2) for d in dur],
                      "ate_trace": trace, "seconds": {"centralised": round(t_c, 1), "admm": round(t_a, 1)}, "rho_trace": [round(h["rho"], 3) for h in hist][:: max(1, len(hist) // 12)]}), flush=True)


if __name__ == "__main__":
    main()
