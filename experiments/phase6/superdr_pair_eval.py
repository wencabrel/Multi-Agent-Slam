"""Phase 6: a Super4DR day / night pair (same place, different lighting) through the unchanged pipeline, scored in map space (no reference trajectory exists).

For the pair (A, B): keyframe point windows from the planar radar-inertial odometry (superdr_odometry.py; the window construction of snail_build.py), ring retrieval, geometry-only
verification (verify_bev + refine_transform), acceptance contrast >= 3 and agreement >= 4 (agreement needs >= 5 candidates; the shortlist is min(30, keyframes)), consensus placement, drift-field
fusion with the single inter-session sigma, knots every KNOT keyframes (sequences are 18-80 keyframes long, so 10 instead of 50).  Reported: keyframes, accepted edges, the accepted
edges' mutual consistency (spread of the relative poses implied for the second session's frame), and the cross-session map agreement (median nearest-neighbour distance A -> B over the
points of A that have a point of B within 10 m under the rigid placement, rigid placement -> fused; share within 1 / 2 m).  Writes a BEV figure (--fig).

usage: PYTHONPATH=. python experiments/phase6/superdr_pair_eval.py --repo . --cache <dir> --a canteen --b canteen_night [--fig out.png]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from core.consensus.central_field import optimise_fields
from core.consensus.placement import MIN_SUPPORT, place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import compose, inverse, relative

HERE = Path(__file__).resolve().parent


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


pc = _load(HERE / "payload_compare.py", "payload_compare")
se = _load(HERE / "snail_eval.py", "snail_eval")
sb = _load(HERE / "snail_build.py", "snail_build")
ODO, INTER = se.ODO_SIG, se.INTER_SIG
KNOT, MAXP, PER_FRAME = 10, 512, 24


def session(cache, seq):
    z = np.load(cache / f"superdr_{seq}_ro.npz")
    pts, off, R, p, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
    kf = sb.proto_keyframes(p)
    n, nF = len(kf), len(R)
    seg = np.r_[kf, nF]
    rng = np.random.default_rng(0)
    sub = []
    for f in range(nF):
        P = pts[off[f] : off[f + 1], :3]
        if len(P) > PER_FRAME:
            P = P[rng.choice(len(P), PER_FRAME, replace=False)]
        sub.append(P @ R[f].T + p[f])
    out, cnt = np.zeros((n, MAXP, 3), np.float32), np.zeros(n, np.int32)
    for i in range(n):
        lo, hi = seg[max(0, i - 2)], seg[min(n - 1, i + 2) + 1]
        W = np.concatenate(sub[lo:hi])
        L = (W - p[kf[i]]) @ R[kf[i]]
        L = L[np.abs(L[:, 2]) <= 3.0]
        L = L[rng.permutation(len(L))][:MAXP]
        out[i, : len(L)] = L
        cnt[i] = len(L)
    pose = np.c_[p[kf][:, 0], p[kf][:, 1], np.arctan2(R[kf][:, 1, 0], R[kf][:, 0, 0])]
    return dict(pts=out, cnt=cnt, R=R[kf], p=p[kf], t=t[kf], pose=pose, frames=dict(pts=pts, off=off, R=R, p=p, t=t))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--fig", type=Path, default=None)
    a = ap.parse_args()
    SA, SB = session(a.cache, a.a), session(a.cache, a.b)
    print(f"{a.a}: {len(SA['t'])} keyframes ({SA['pose'].shape[0] * 10} m); {a.b}: {len(SB['t'])} keyframes", flush=True)
    sess = [SA, SB]
    inter = []
    for ia in range(2):
        for ib in range(2):
            if ia == ib:
                continue
            ZA, ZB = sess[ia], sess[ib]
            fa = np.stack([se.ring(w) for w in pc.windows_points(ZA, 512)])
            fb = np.stack([se.ring(w) for w in pc.windows_points(ZB, 512)])
            z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)
            fa, fb = z(fa), z(fb)
            fa /= np.maximum(np.linalg.norm(fa, axis=1, keepdims=True), 1e-9)
            fb /= np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-9)
            D = 1.0 - fa @ fb.T
            pc.K_CAND = min(30, D.shape[1])
            cons = pc.constraints(pc.windows_points(ZA, a.M), pc.windows_points(ZB, a.M), D, {"p": ZB["p"], "R": ZB["R"]})
            acc = [(q, k, zz, s, c, ag) for q, k, zz, s, c, ag in cons if c >= 3 and ag >= min(4, pc.K_CAND)]
            print(f"  {['A','B'][ia]}->{['A','B'][ib]}: {len(cons)} queries, accepted {len(acc)} (contrast >= 3, agreement >= 4)", flush=True)
            inter += [(ib, int(k), ia, int(q), zz) for q, k, zz, *_ in acc]
    out = {"pair": f"{a.a} / {a.b}", "keyframes": [len(SA["t"]), len(SB["t"])], "accepted_edges": len(inter)}
    if len(inter) < 3:
        print(json.dumps(out))
        return
    # mutual consistency: the rigid offset each edge proposes for the second session (A frame -> B frame); spread of the proposals
    P0 = [SA["pose"].copy(), SB["pose"].copy()]
    odo = [[(k, k + 1, relative(p[k], p[k + 1]), *ODO) for k in range(len(p) - 1)] for p in P0]
    prop = []
    for e in inter:
        if e[0] == 0 and e[2] == 1:                                   # owner A node, other B node: B's node pose = compose(A node, z)
            tgt, cur = compose(P0[0][e[1]], e[4]), P0[1][e[3]]
        elif e[0] == 1 and e[2] == 0:                                 # owner B node, other A node: B's node pose = compose(A node, inverse(z))
            tgt, cur = compose(P0[0][e[3]], inverse(e[4])), P0[1][e[1]]
        else:
            continue
        prop.append(compose(tgt, inverse(cur)))                       # world transform taking B's pose to the target
    prop = np.array(prop)
    th = np.arctan2(np.median(np.sin(prop[:, 2])), np.median(np.cos(prop[:, 2])))
    out["edge_offset_proposals"] = {"n": len(prop), "heading_median_deg": round(float(np.degrees(th)), 1), "heading_spread_MAD_deg": round(float(np.degrees(1.4826 * np.median(np.abs(np.angle(np.exp(1j * (prop[:, 2] - th))))))), 2),
                                    "translation_spread_MAD_m": round(float(1.4826 * np.median(np.linalg.norm(prop[:, :2] - np.median(prop[:, :2], axis=0), axis=1))), 2)}
    Pb, support = place_sessions(P0, inter, min_support=MIN_SUPPORT, return_support=True)
    out["placement_support_edges"] = {str(k): int(v) for k, v in support.items()}
    if any(v < MIN_SUPPORT for v in support.values()) or 1 not in support:
        out["verdict"] = f"insufficient evidence: the placement is supported by {support.get(1, 0)} edges (< {MIN_SUPPORT}); the sessions are not fused"
        print(json.dumps(out), flush=True)
        return
    Pf = optimise_fields(Pb, odo, [Edge(e[0], e[1], e[2], e[3], e[4], *INTER) for e in inter], KNOT)
    # map-space agreement
    def world(S, Pk):
        fr = S["frames"]
        G = np.array([compose(Pk[k], inverse(S["pose"][k])) for k in range(len(Pk))])
        G[:, 2] = np.unwrap(G[:, 2])
        Gi = np.stack([np.interp(fr["t"], S["t"], G[:, c]) for c in range(3)], 1)
        out_ = []
        rng = np.random.default_rng(0)
        for f in range(0, len(fr["R"]), 3):
            Q = fr["pts"][fr["off"][f] : fr["off"][f + 1], :3]
            Q = Q[np.abs(Q[:, 2]) <= 3.0]
            if len(Q) > 150:
                Q = Q[rng.choice(len(Q), 150, replace=False)]
            w = (Q @ fr["R"][f].T + fr["p"][f])[:, :2]
            c, s = np.cos(Gi[f, 2]), np.sin(Gi[f, 2])
            out_.append(np.stack([c * w[:, 0] - s * w[:, 1] + Gi[f, 0], s * w[:, 0] + c * w[:, 1] + Gi[f, 1]], 1))
        return np.concatenate(out_)
    base = [world(SA, Pb[0]), world(SB, Pb[1])]
    fused = [world(SA, Pf[0]), world(SB, Pf[1])]
    rows = {}
    for lab, (x, y) in (("A->B", (0, 1)), ("B->A", (1, 0))):
        d0, _ = cKDTree(base[y]).query(base[x])
        sel = d0 < 10.0
        d1, _ = cKDTree(fused[y]).query(fused[x][sel])
        f = lambda d: {"median_m": round(float(np.median(d)), 2), "within_1m": round(float((d < 1).mean()), 3), "within_2m": round(float((d < 2).mean()), 3)}
        rows[lab] = {"overlap_points": int(sel.sum()), "base": f(d0[sel]), "fused": f(d1)}
    out["map_agreement"] = rows
    print(json.dumps(out), flush=True)
    if a.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(15, 7))
        for axx, (title, mp) in zip(ax, (("rigid placement (no drift correction)", base), ("drift-field fusion", fused))):
            axx.scatter(mp[0][:, 1], mp[0][:, 0], s=0.5, c="tab:orange", label=f"{a.a} (day)")
            axx.scatter(mp[1][:, 1], mp[1][:, 0], s=0.5, c="tab:blue", label=f"{a.b} (night)")
            axx.set_aspect("equal")
            axx.set_title(title)
            axx.legend(markerscale=12)
        fig.tight_layout()
        fig.savefig(a.fig, dpi=80)


if __name__ == "__main__":
    main()
