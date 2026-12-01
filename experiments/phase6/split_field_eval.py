"""Phase 6: pseudo-multi-agent split (guideline stress test) with the FINAL pipeline: one session cut into two chunks acting as two agents.

Chunk 0 = keyframes [0, h), chunk 1 = [h, N); no odometry edge across the cut; the inter-chunk edges are the verified start-to-end closures of split_pgo_eval.py (candidates from the
other chunk, >= 30 keyframes away).  Chunk 1 is placed by consensus; fusion = drift field + GNC-TLS + field prior (central_field), single inter-session sigma; then the edge audit
and the decentralised ADMM (2 agents) against the centralised optimum.  Scored by the ATE of the whole trajectory and of each chunk (reference only), against: the unsplit odometry,
a single agent with the same closures, and the two chunks alone.  (The best constraint alone re-anchors chunk 1 and is itself a closure, so the whole-trajectory ATE of the
two-agent fusion is compared with the single-agent-with-closures run, not with 'no closures'.)

usage: PYTHONPATH=. python experiments/phase6/split_field_eval.py --repo . --cache <w7cache> --session loop2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.placement import place_sessions
from core.consensus.riemannian_admm import Edge, admm, objective
from core.consensus.trajectory_pgo import relative

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("vertical_eval", HERE / "vertical_eval.py")
ve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ve)
ae, m = ve.ae, ve.m
ODO, INTER = (0.141, np.radians(0.578)), (1.39, np.radians(0.91))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--session", default="loop2")
    a = ap.parse_args()
    repo = a.repo.resolve()
    S = m.load_session(repo, a.session)
    n = len(S["pose"])
    h = n // 2
    z = np.load(a.cache / f"constraints_ntu_{a.session}_oculii__ntu_{a.session}_oculii_split.npz")
    cons = [(int(q), int(k), zz) for q, k, zz in zip(z["q"], z["k"], z["z"])]
    cs = lambda i: (0, i) if i < h else (1, i - h)
    P = [S["pose"][:h].copy(), S["pose"][h:].copy()]
    odo = [[(k, k + 1, relative(P[c][k], P[c][k + 1]), *ODO) for k in range(len(P[c]) - 1)] for c in (0, 1)]
    inter = []
    for q, k, zz in cons:
        (ck, nk), (cq, nq) = cs(k), cs(q)
        inter.append(Edge(ck, nk, cq, nq, zz, *INTER))                # pose of q in k's frame: owner k's chunk
    tuples = [(e.pa, e.ia, e.pb, e.ib, e.z) for e in inter]
    P0 = place_sessions(P, tuples)
    whole = lambda Ps: np.vstack(Ps)
    ate3 = lambda poses: ve.comps(S, poses)                           # 3-D / horizontal / vertical, rigid alignment of the whole trajectory
    out = {"session": a.session, "keyframes": n, "cut": h, "closures": len(inter),
           "ATE_3D_horizontal_vertical_m": {"unsplit odometry": [round(x, 1) for x in ate3(S["pose"])]}}
    # single agent with the same closures (indices in the unsplit session)
    E1 = [Edge(0, (cs_k[1] + (0 if cs_k[0] == 0 else h)), 0, (cs_q[1] + (0 if cs_q[0] == 0 else h)), e.z, *INTER) for e, cs_k, cs_q in [(e, (e.pa, e.ia), (e.pb, e.ib)) for e in inter]]
    odo1 = [[(k, k + 1, relative(S["pose"][k], S["pose"][k + 1]), *ODO) for k in range(n - 1)]]
    F1 = optimise_fields([S["pose"].copy()], odo1, E1, 50)
    out["ATE_3D_horizontal_vertical_m"]["single agent with the same closures"] = [round(x, 1) for x in ate3(F1[0])]
    # two agents: centralised fusion
    F2 = optimise_fields(P0, odo, inter, 50)
    out["ATE_3D_horizontal_vertical_m"]["two agents, fused (centralised)"] = [round(x, 1) for x in ate3(whole(F2))]
    # two agents with only the best single constraint (control: re-anchoring)
    best = max(range(len(inter)), key=lambda i: z["s"][i])
    Fb = optimise_fields(P0, odo, [inter[best]], 50)
    out["ATE_3D_horizontal_vertical_m"]["two agents, best single constraint only (itself a closure)"] = [round(x, 1) for x in ate3(whole(Fb))]
    # chunk-wise ATE alone vs fused (each chunk aligned on its own)
    for c, sl in ((0, slice(0, h)), (1, slice(h, n))):
        Sc = {k: (v[sl] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in S.items()}
        out[f"chunk{c}_ATE_3D_m"] = {"alone": round(float(m.ate_of(Sc, P[c])), 2), "fused": round(float(m.ate_of(Sc, F2[c])), 2)}
    # edge audit + decentralised ADMM vs the centralised optimum of the kept edges
    F2a, keep = optimise_fields(P0, odo, inter, 50, return_weights=True)
    kept = [e for e, kp in zip(inter, keep) if kp]
    out["edges_kept_by_audit"] = int(len(kept))
    Cs = optimise_fields(P0, odo, kept, 50, gnc_c2=None, schedule=None)
    trace = []
    X, hist = admm(P0, odo, kept, rho=0.05, rho_max=100.0, iters=200, tol=1e-3, knot_spacing=50, alpha=1.8, adapt=False,
                   callback=lambda it, X_, h_: trace.append((it, ate3(whole(X_))[0])) if it in (5, 10, 20, 30, 50, 100, 150, 200) else None)
    k_ = next((i for i, hh in enumerate(hist) if hh["primal_m"] < 1e-3 and hh["dz_m"] < 1e-3), None)
    diff = np.concatenate([np.linalg.norm(X[c][:, :2] - Cs[c][:, :2], axis=1) for c in (0, 1)])
    out["admm_2_agents"] = {"iterations_run": len(hist), "iterations_to_primal_and_dual_1e-3": None if k_ is None else k_ + 1, "primal_last_m": round(hist[-1]["primal_m"], 5),
                            "objective_over_centralised": round(objective(X, odo, kept) / objective(Cs, odo, kept), 4), "position_difference_median_m": round(float(np.median(diff)), 3),
                            "position_difference_max_m": round(float(diff.max()), 3), "consensus_MB": round(sum(hh["bytes"] for hh in hist) / 1e6, 3),
                            "whole_ATE_3D_by_iteration": [[i, round(v, 1)] for i, v in trace], "whole_ATE_3D_centralised": round(ate3(whole(Cs))[0], 1), "whole_ATE_3D_admm": round(ate3(whole(X))[0], 1)}
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
