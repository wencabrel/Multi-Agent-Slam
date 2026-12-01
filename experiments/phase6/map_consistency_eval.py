"""Phase 6: map-space evidence for the fusion: do the sessions' radar maps agree after the drift-field fusion?  (no reference pose is used by the metric)

Per dataset the static radar points of every session (every STEP-th frame, PER_FRAME points, |z_sensor| <= 3 m) are placed in the common frame with (a) BASE = the consensus rigid
placement of the session (the best an odometry-only multi-session map can do) and (b) FUSED = the placement followed by the drift-field fusion (SE(2) correction of the keyframe poses,
interpolated to the frames by time).  For an ordered session pair (A, B) the evaluation set is the points of A that have a point of B within OVERLAP_M metres under BASE (the same set for
both); reported: the median nearest-neighbour distance A -> B (horizontal), and the shares within 0.5 / 1 / 2 m, base vs fused.  Averaged over both directions of each pair.

usage: PYTHONPATH=. python experiments/phase6/map_consistency_eval.py --repo . --ntu-cache <w7cache> --snail <snail dir> --snail-constraints <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from core.consensus.central_field import optimise_fields
from core.consensus.placement import place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import compose, inverse, relative

HERE = Path(__file__).resolve().parent
STEP, PER_FRAME, OVERLAP_M = 4, 48, 10.0


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def corrections(P0, P1, t_kf):
    """per-keyframe world correction G_k = P1_k o P0_k^-1 (SE(2)) -> (x, y, unwrapped yaw) arrays."""
    G = np.array([compose(P1[k], inverse(P0[k])) for k in range(len(P0))])
    G[:, 2] = np.unwrap(G[:, 2])
    return G


def session_points(cache_npz, t_kf, G, rng):
    """map points (x, y) in the common frame: odometry-frame points, then the correction G interpolated to the frame time."""
    z = np.load(cache_npz, allow_pickle=True)
    pts, off, R, p, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
    out = []
    for f in range(0, len(R), STEP):
        P = pts[off[f] : off[f + 1], :3]
        P = P[np.abs(P[:, 2]) <= 3.0]
        if len(P) > PER_FRAME:
            P = P[rng.choice(len(P), PER_FRAME, replace=False)]
        if not len(P):
            continue
        w = P @ R[f].T + p[f]                                         # odometry-frame world coordinates
        gx, gy, gt = (np.interp(t[f], t_kf, G[:, c]) for c in range(3))
        c, s = np.cos(gt), np.sin(gt)
        out.append(np.stack([c * w[:, 0] - s * w[:, 1] + gx, s * w[:, 0] + c * w[:, 1] + gy], 1))
    return np.concatenate(out)


def pair_metrics(base, fused, a, b):
    tb = cKDTree(base[b])
    d0, _ = tb.query(base[a])
    sel = d0 < OVERLAP_M
    d1, _ = cKDTree(fused[b]).query(fused[a][sel])
    f = lambda d: {"median_m": round(float(np.median(d)), 2), "within_0.5m": round(float((d < 0.5).mean()), 3), "within_1m": round(float((d < 1).mean()), 3), "within_2m": round(float((d < 2).mean()), 3)}
    return int(sel.sum()), f(d0[sel]), f(d1)


def evaluate(name, names, caches, t_kf, P0, Pb, Pf, rng):
    base, fused = {}, {}
    Gb = {n: corrections(P0[n], Pb[n], t_kf[n]) for n in names}
    Gf = {n: corrections(P0[n], Pf[n], t_kf[n]) for n in names}
    for n in names:
        base[n] = session_points(caches[n], t_kf[n], Gb[n], np.random.default_rng(0))
        fused[n] = session_points(caches[n], t_kf[n], Gf[n], np.random.default_rng(0))
    rows = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            r = [pair_metrics(base, fused, a, b), pair_metrics(base, fused, b, a)]
            rows[f"{a}-{b}"] = {"overlap_points": [r[0][0], r[1][0]],
                                "median_nn_m": {"base": [r[0][1]["median_m"], r[1][1]["median_m"]], "fused": [r[0][2]["median_m"], r[1][2]["median_m"]]},
                                "within_1m": {"base": [r[0][1]["within_1m"], r[1][1]["within_1m"]], "fused": [r[0][2]["within_1m"], r[1][2]["within_1m"]]},
                                "within_2m": {"base": [r[0][1]["within_2m"], r[1][1]["within_2m"]], "fused": [r[0][2]["within_2m"], r[1][2]["within_2m"]]}}
    print(json.dumps({"dataset": name, "pairs": rows}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ntu-cache", type=Path, required=True)
    ap.add_argument("--snail", type=Path, required=True)
    ap.add_argument("--snail-constraints", type=Path, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    rng = np.random.default_rng(0)
    # ---- NTU
    ae = _load(HERE / "admm_eval.py", "admm_eval")
    S, P, odo, inter = ae.build(repo, "az30_rio_win150c100_ctrS", a.ntu_cache, (1.39, 0.91, 1.39, 0.91), (0.141, 0.578))
    F = optimise_fields(P, odo, inter, 50)
    names = ae.NAMES
    evaluate("NTU loop1/2/3", names, {n: repo / f"outputs/p5_snail/cache/ntu_{n}_oculii_ro.npz" for n in names}, {n: S[n]["t"] for n in names},
             {n: S[n]["pose"] for n in names}, {n: P[i] for i, n in enumerate(names)}, {n: F[i] for i, n in enumerate(names)}, rng)
    # ---- SNAIL
    se = _load(HERE / "snail_eval.py", "snail_eval")
    SS = {n: se.load(a.snail, n) for n in se.NAMES}
    inter = []
    for ia, A in enumerate(se.NAMES):
        for ib, B in enumerate(se.NAMES):
            if A == B:
                continue
            z = np.load(a.snail_constraints / f"constraints_128_{A}__{B}.npz")
            ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
            inter += [(ib, int(k), ia, int(q), zz) for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok])]
    P0 = [SS[n]["pose"].copy() for n in se.NAMES]
    odo = [[(k, k + 1, relative(SS[n]["pose"][k], SS[n]["pose"][k + 1]), *se.ODO_SIG) for k in range(len(SS[n]["pose"]) - 1)] for n in se.NAMES]
    Pb = place_sessions(P0, inter)
    E = [Edge(e[0], e[1], e[2], e[3], e[4], *se.INTER_SIG) for e in inter]
    Ff = optimise_fields(Pb, odo, E, 50)
    names = se.NAMES
    evaluate("SNAIL R/S/D", names, {n: repo / f"outputs/p5_snail/cache/snail_{n}_oculii_ro.npz" for n in names}, {n: SS[n]["t"] for n in names},
             {n: P0[i] for i, n in enumerate(names)}, {n: Pb[i] for i, n in enumerate(names)}, {n: Ff[i] for i, n in enumerate(names)}, rng)


if __name__ == "__main__":
    main()
