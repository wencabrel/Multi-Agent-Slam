"""Phase 6: does the result hold beyond one set of drift realisations?  Two analyses that reuse the verified edges (no new association), both datasets, XY (horizontal).

PAIRS: every session fused with every single partner (ordered pairs X | Y; X's XY ATE with the edges X<->Y and X's and Y's own closures): odometry vs fused, the reduction, and how it
depends on the partner.
CHUNKS (pseudo-multi-agent ensemble): every session is cut into K chunks at random points (cut positions jittered around equal spacing, seeded), NO odometry link across a cut, so
every chunk is an independent agent with its own drift realisation; the existing edges are re-indexed.  Chunks are placed by consensus (>= MIN_SUPPORT agreeing edges, else excluded)
and fused (drift field, GNC-TLS, field prior).  Score: the XY ATE of the UNION of all placed chunks against the reference radar positions with ONE rigid alignment (global map
consistency of the multi-agent map), for the rigid placement alone and after the fusion, over SEEDS random chunkings; the share of chunks improved on their own (own alignment).

usage: PYTHONPATH=. python experiments/phase6/ensemble_eval.py --repo . --ntu-payload <dir> --ntu-cache <w7cache> --snail <dir> --seeds 20 [--chunks 3]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.placement import MIN_SUPPORT, place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.segments import split
from core.consensus.trajectory_pgo import relative

HERE = Path(__file__).resolve().parent


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


se = _load(HERE / "snail_eval.py", "snail_eval")
ae = _load(HERE / "admm_eval.py", "admm_eval")
ODO, INTER = se.ODO_SIG, se.INTER_SIG
rigid2 = _load(HERE / "map_union_eval.py", "map_union_eval").rigid2


def rmse_align(est, ref):
    R, t = rigid2(est, ref)
    return float(np.sqrt(np.mean(np.sum((est @ R.T + t - ref) ** 2, axis=1))))


def load_ntu(repo, payload):
    E = ae.m.cpe.pae.tcd.inv._livox_extrinsic(repo)
    Et = E[:2, 3]
    S = {n: ae.m.load_session(repo, n) for n in ae.NAMES}
    names = list(ae.NAMES)
    edges = []
    for ia, A in enumerate(names):
        for ib, B in enumerate(names):
            z = np.load(payload / f"constraints_points_128_{A}__{B}.npz")
            ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
            edges += [(ib, int(k), ia, int(q), zz) for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok])]
    ref = [S[n]["ref_xy"] + np.stack([np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]]) @ Et for y in S[n]["ref_yaw"]]) for n in names]
    return names, [S[n]["pose"].copy() for n in names], ref, edges, [S[n]["t"] for n in names], [repo / f"outputs/p5_snail/cache/ntu_{n}_oculii_ro.npz" for n in names]


def load_snail(data, repo=None):
    names = list(se.NAMES)
    S = {n: se.load(data, n) for n in names}
    edges = []
    for ia, A in enumerate(names):
        for ib, B in enumerate(names):
            z = np.load(data / f"constraints_128_{A}__{B}.npz")
            ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
            edges += [(ib, int(k), ia, int(q), zz) for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok])]
    return names, [S[n]["pose"].copy() for n in names], [S[n]["ref_xy"] for n in names], edges, [S[n]["t"] for n in names], [repo / f"outputs/p5_snail/cache/snail_{n}_oculii_ro.npz" for n in names]


def cloud(cache, rng):
    """sampled static points of a session in its odometry frame: (xy [N, 2], frame time [N]); every 3rd frame, 120 points, |z_sensor| <= 4 m."""
    z = np.load(cache, allow_pickle=True)
    pts, off, R, p, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
    W, T = [], []
    for f in range(0, len(R), 3):
        Q = pts[off[f] : off[f + 1], :3]
        Q = Q[np.abs(Q[:, 2]) <= 4.0]
        if len(Q) > 120:
            Q = Q[rng.choice(len(Q), 120, replace=False)]
        if len(Q):
            W.append((Q @ R[f].T + p[f])[:, :2])
            T.append(np.full(len(Q), t[f]))
    return np.concatenate(W), np.concatenate(T)


def chunk_points(C, tk, P0k, Pk):
    """the points of a chunk (clouds C = (xy, time)) in the frame of the keyframe poses Pk (the chunk's own odometry poses P0k replaced by Pk): the SE(2) correction G_k = Pk o P0k^-1
    interpolated to the frame time."""
    from core.consensus.trajectory_pgo import compose, inverse

    W, T = C
    m = (T >= tk[0]) & (T <= tk[-1])
    G = np.array([compose(Pk[k], inverse(P0k[k])) for k in range(len(Pk))])
    G[:, 2] = np.unwrap(G[:, 2])
    g = np.stack([np.interp(T[m], tk, G[:, c]) for c in range(3)], 1)
    w = W[m]
    c, s = np.cos(g[:, 2]), np.sin(g[:, 2])
    return np.stack([c * w[:, 0] - s * w[:, 1] + g[:, 0], s * w[:, 0] + c * w[:, 1] + g[:, 1]], 1)


def pair_agreement(items):
    """items: [(session, base points, fused points)]; for chunk pairs of different sessions: median NN distance A->B over the A points with a B point within 10 m under the base placement,
    base vs fused (same points).  -> list of (base median, fused median)."""
    from scipy.spatial import cKDTree

    out = []
    for i in range(len(items)):
        for j in range(len(items)):
            if i == j or items[i][0] == items[j][0]:
                continue
            d0, _ = cKDTree(items[j][1]).query(items[i][1])
            sel = d0 < 10.0
            if sel.sum() < 3000:
                continue
            d1, _ = cKDTree(items[j][2]).query(items[i][2][sel])
            out.append((float(np.median(d0[sel])), float(np.median(d1))))
    return out


def odo_of(P):
    return [[(k, k + 1, relative(p[k], p[k + 1]), *ODO) for k in range(len(p) - 1)] for p in P]


def pairs(name, names, P, ref, edges):
    rows = []
    for x in range(len(names)):
        for y in range(len(names)):
            if x == y:
                continue
            keep = {x: 0, y: 1}
            sub = [(keep[e[0]], e[1], keep[e[2]], e[3], e[4]) for e in edges if e[0] in keep and e[2] in keep]
            Ps = [P[x].copy(), P[y].copy()]
            Pb, support = place_sessions(Ps, sub, min_support=MIN_SUPPORT, return_support=True)
            F = optimise_fields(Pb, odo_of(Ps), [Edge(e[0], e[1], e[2], e[3], e[4], *INTER) for e in sub], 50)
            o = rmse_align(P[x][:, :2], ref[x])
            f = rmse_align(F[0][:, :2], ref[x])
            rows.append((names[x], names[y], len(sub), o, f))
            print(f"  {names[x]} | {names[y]}: {o:.2f} -> {f:.2f} ({100 * (1 - f / o):+.0f} %), {len(sub)} edges", flush=True)
    print(f"\n{name}: session X fused with a single partner Y (XY ATE, m), summary:")
    red = np.array([100 * (1 - f / o) for *_a, o, f in rows])
    print(f"  {len(rows)} combinations: reduction mean {red.mean():.1f} %, min {red.min():.1f} %, max {red.max():.1f} %, improved {int((red > 0).sum())} of {len(rows)}")
    return red


def chunking(P, ref, edges, sd, K):
    """one random chunking: -> (P_seg, edges_seg, seg_map, ref_seg)."""
    rng = np.random.default_rng(1000 + sd)
    cuts = []
    for p in P:
        n = len(p)
        base = np.arange(1, K) * n / K
        cuts.append(np.clip(base + rng.uniform(-0.2, 0.2, K - 1) * n / K, 20, n - 20).astype(int).tolist())
    Pseg, odo, eseg, seg_map = split(P, [(*e, 1.39, np.radians(0.91), 0.0) for e in edges], [np.arange(len(p)) * 1.0 for p in P], ODO, cuts=cuts, soft_links=False)
    return Pseg, eseg, seg_map, [ref[s][a:b] for s, a, b in seg_map]


def chunks(name, names, P, ref, edges, seeds, K, seed0=0, tkf=None, caches=None):
    clouds = [cloud(c, np.random.default_rng(0)) for c in caches]
    out = {"agree": [], "agree_share": [], "base": [], "fused": [], "placed": [], "n_chunks": [], "chunk_improved": []}
    for sd in range(seed0, seed0 + seeds):
        Pseg, eseg, seg_map, refseg = chunking(P, ref, edges, sd, K)
        odo = odo_of(Pseg)
        Pb, support = place_sessions(Pseg, eseg, min_support=MIN_SUPPORT, return_support=True, greedy=True)
        placed = [0] + [i for i in range(1, len(Pseg)) if support.get(i, 0) >= MIN_SUPPORT]
        E = [Edge(e[0], e[1], e[2], e[3], e[4], e[5], e[6]) for e in eseg if e[0] in placed and e[2] in placed]
        remap = {c: i for i, c in enumerate(placed)}
        Pp = [Pb[c] for c in placed]
        Ep = [Edge(remap[e.pa], e.ia, remap[e.pb], e.ib, e.z, e.st, e.sr) for e in E]
        F = optimise_fields(Pp, odo_of(Pp), Ep, 50)
        refp = np.concatenate([refseg[c] for c in placed])
        out["base"].append(rmse_align(np.concatenate([p[:, :2] for p in Pp]), refp))
        out["fused"].append(rmse_align(np.concatenate([p[:, :2] for p in F]), refp))
        out["n_chunks"].append((len(Pseg), len(placed)))
        out.setdefault("len_m", []).append(float(np.mean([np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum() for p in Pseg])))
        out["placed"].append(len(placed) / len(Pseg))
        imp = [rmse_align(F[i][:, :2], refseg[c]) < rmse_align(Pseg[c][:, :2], refseg[c]) for i, c in enumerate(placed)]
        out["chunk_improved"].append(float(np.mean(imp)))
        items = []
        for i, c in enumerate(placed):
            s_, a_, b_ = seg_map[c]
            tk = tkf[s_][a_:b_]
            P0k = P[s_][a_:b_]
            items.append((s_, chunk_points(clouds[s_], tk, P0k, Pp[i]), chunk_points(clouds[s_], tk, P0k, F[i])))
        ag = pair_agreement(items)
        out["agree"].append(float(np.median([b / a for a, b in ag])) if ag else float("nan"))
        out["agree_share"].append(float(np.mean([b < a for a, b in ag])) if ag else float("nan"))
        print(f"  seed {sd}: {len(Pseg)} chunks, {len(placed)} placed, union ATE rigid placement {out['base'][-1]:.1f} -> fused {out['fused'][-1]:.1f} m, chunks improved on their own {100 * out['chunk_improved'][-1]:.0f} %, cross-session map agreement (median NN, fused / base) {out['agree'][-1]:.2f} over {len(ag)} chunk pairs, improved in {100 * out['agree_share'][-1]:.0f} %", flush=True)
    b, f = np.array(out["base"]), np.array(out["fused"])
    red = 100 * (1 - f / b)
    print(f"{name} chunk ensemble ({seeds} random chunkings, K = {K}, mean chunk length {np.mean(out['len_m']):.0f} m): union ATE rigid placement {b.mean():.1f} +- {b.std(ddof=1):.1f} m -> fused {f.mean():.1f} +- {f.std(ddof=1):.1f} m; "
          f"reduction {red.mean():.1f} % +- {red.std(ddof=1):.1f} (min {red.min():.1f} %, max {red.max():.1f} %); fused better in {int((f < b).sum())} of {seeds}; chunks placed {100 * np.mean(out['placed']):.0f} %; "
          f"chunks improved on their own {100 * np.mean(out['chunk_improved']):.0f} %; cross-session MAP AGREEMENT (reference-free) median NN distance fused / base = {np.nanmean(out['agree']):.2f} +- {np.nanstd(out['agree'], ddof=1):.2f} (1.00 = no change), chunk pairs improved {100 * np.nanmean(out['agree_share']):.0f} %", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ntu-payload", type=Path, required=True)
    ap.add_argument("--snail", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0, help="first seed of the chunkings")
    ap.add_argument("--only", choices=["pairs", "chunks"], default=None)
    ap.add_argument("--dataset", choices=["NTU4DRadLM", "SNAIL"], default=None)
    a = ap.parse_args()
    repo = a.repo.resolve()
    data = {"NTU4DRadLM": lambda: load_ntu(repo, a.ntu_payload), "SNAIL": lambda: load_snail(a.snail, repo)}
    for name, loader in data.items():
        if a.dataset and name != a.dataset:
            continue
        names, P, ref, edges, tkf, caches = loader()
        print(f"\n=== {name}: {len(names)} sessions, {len(edges)} edges (cross + within-session)")
        if a.only != "chunks":
            pairs(name, names, P, ref, edges)
        if a.only != "pairs":
            chunks(name, names, P, ref, edges, a.seeds, a.chunks, a.seed0, tkf, caches)


if __name__ == "__main__":
    main()
