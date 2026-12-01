"""Phase 6: the whole pipeline on SNAIL (second dataset), unchanged from NTU: no learned component, nothing retuned.

stage `constraints` (one ordered pair): W7 windows from the nested point sets (budget M items of 4 B per keyframe), handcrafted ring retrieval (10 rings of 10 m,
log1p counts, per-session z-score, cosine) -> top-30 candidates -> verify_bev + refine_transform -> every query's best candidate with correlation, contrast and agreement
(payload_compare.constraints); saved to <out>/constraints_<M>_<A>__<B>.npz.
stage `fuse`: accept contrast >= C and >= 4 of 5 candidates agreeing; consensus placement of the sessions; drift-field fusion with the single inter-session sigma
(1.39 m / 0.91 deg) and the odometry sigma (0.141 m / 0.578 deg) calibrated on NTU, graduated non-convexity + field prior; knots every 50 keyframes.
Scored per session by the 2-D ATE of the keyframe positions against the reference (rigid 2-D alignment), odometry vs fused, with the 30 %-wrong-edges control;
accepted edges are compared with the reference relative pose (scoring only).

usage: PYTHONPATH=. python experiments/phase6/snail_eval.py --stage constraints --repo . --data <snail dir> --nyu <w7cache> --out <dir> --pair 0 --M 128
       PYTHONPATH=. python experiments/phase6/snail_eval.py --stage fuse --repo . --data <snail dir> --out <dir> --M 128 --contrast 3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.placement import place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import relative, wrap

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("payload_compare", HERE / "payload_compare.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)
NAMES = ("R", "S", "D")
PAIRS = [("R", "S"), ("S", "R"), ("R", "D"), ("D", "R"), ("S", "D"), ("D", "S"), ("R", "R"), ("S", "S"), ("D", "D")]   # the last three: within-session closures (pairs 6-8)
MIN_GAP = 30
ODO_SIG, INTER_SIG = (0.141, np.radians(0.578)), (1.39, np.radians(0.91))


def ring(w):
    r = np.hypot(w[:, 0], w[:, 1])
    b = np.minimum((r / 10.0).astype(int), 9)
    return np.log1p(np.bincount(b, minlength=10)[:10].astype(float))


def ate_xy(est, ref):
    me, mr = est.mean(0), ref.mean(0)
    U, _, Vt = np.linalg.svd((est - me).T @ (ref - mr))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return float(np.sqrt(np.mean(np.sum((est @ R.T + (mr - R @ me) - ref) ** 2, axis=1))))


def load(data, s):
    z = dict(np.load(data / f"snail_{s}.npz"))
    z["pose"] = np.c_[z["p"][:, 0], z["p"][:, 1], np.arctan2(z["R"][:, 1, 0], z["R"][:, 0, 0])]
    return z


def stage_constraints(a):
    A, B = PAIRS[a.pair]
    ZA, ZB = load(a.data, A), load(a.data, B)
    fa = np.stack([ring(w) for w in pc.windows_points(ZA, 512)])
    fb = np.stack([ring(w) for w in pc.windows_points(ZB, 512)])
    z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)
    fa, fb = z(fa), z(fb)
    fa /= np.maximum(np.linalg.norm(fa, axis=1, keepdims=True), 1e-9)
    fb /= np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-9)
    D = 1.0 - fa @ fb.T
    if A == B:                                                     # within-session closures: candidates at least MIN_GAP keyframes away (a neighbour in time matches trivially)
        idx = np.arange(len(D))
        D = np.where(np.abs(idx[:, None] - idx[None, :]) >= MIN_GAP, D, np.inf)
    WA, WB = pc.windows_points(ZA, a.M), pc.windows_points(ZB, a.M)
    cons = pc.constraints(WA, WB, D, {"p": ZB["p"], "R": ZB["R"]})
    np.savez(a.out / f"constraints_{a.M}_{A}__{B}.npz", q=[c[0] for c in cons], k=[c[1] for c in cons], z=np.array([c[2] for c in cons]).reshape(-1, 3),
             s=[c[3] for c in cons], contrast=[c[4] for c in cons], agree=[c[5] for c in cons])
    print(f"{A}->{B} M={a.M}: {len(cons)} queries", flush=True)


def stage_fuse(a):
    S = {n: load(a.data, n) for n in NAMES}
    ref = {n: np.c_[S[n]["ref_xy"], S[n]["ref_yaw"]] for n in NAMES}
    inter, errs, per_pair, cls = [], [], {}, {"same": 0, "opposite": 0}
    for ia, A in enumerate(NAMES):
        for ib, B in enumerate(NAMES):
            if A == B and not a.intra:
                continue
            z = np.load(a.out / f"constraints_{a.M}_{A}__{B}.npz")
            ok = (z["contrast"] >= a.contrast) & (z["agree"] >= 4)
            per_pair[f"{A}->{B}"] = int(ok.sum())
            for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok]):
                inter.append((ib, int(k), ia, int(q), zz))             # pose of A's q in B's k frame: owner B node k
                g = relative(ref[B][k], ref[A][q])
                errs.append(float(np.linalg.norm(zz[:2] - g[:2])))
                cls["opposite" if abs(zz[2]) > np.pi / 2 else "same"] += 1
    P = [S[n]["pose"].copy() for n in NAMES]
    odo = [[(k, k + 1, relative(S[n]["pose"][k], S[n]["pose"][k + 1]), *ODO_SIG) for k in range(len(S[n]["pose"]) - 1)] for n in NAMES]
    out = {"M": a.M, "bytes_per_keyframe": 4 * a.M + 40, "contrast_min": a.contrast, "edges_per_pair": per_pair, "total_edges": len(inter), "edge_class": cls,
           "edge_error_m_median": round(float(np.median(errs)), 2) if errs else None, "edge_share_over_10m": round(float(np.mean(np.array(errs) > 10)), 3) if errs else None,
           "ate_xy_m_odometry": {n: round(ate_xy(S[n]["p"][:, :2], S[n]["ref_xy"]), 2) for n in NAMES}}
    if len(inter) >= 3:
        def run(edges_):
            tuples = [(e[0], e[1], e[2], e[3], e[4]) for e in edges_]
            P0 = place_sessions(P, tuples)
            E = [Edge(e[0], e[1], e[2], e[3], e[4], *INTER_SIG) for e in edges_]
            F = optimise_fields(P0, odo, E, 50)
            return {n: round(ate_xy(F[i][:, :2], S[n]["ref_xy"]), 2) for i, n in enumerate(NAMES)}
        out["ate_xy_m_fused"] = run(inter)
        rng = np.random.default_rng(0)
        wrong = [(e[0], int(rng.integers(0, len(P[e[0]]))) if rng.random() < 0.3 else e[1], e[2], e[3], e[4]) for e in inter]
        out["ate_xy_m_fused_with_30pct_wrong_edges"] = run(wrong)
    print(json.dumps(out), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["constraints", "fuse"], required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pair", type=int, default=0)
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--contrast", type=float, default=3.0)
    ap.add_argument("--intra", action="store_true", help="include the within-session closures (pairs 6-8)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (stage_constraints if a.stage == "constraints" else stage_fuse)(a)


if __name__ == "__main__":
    main()
