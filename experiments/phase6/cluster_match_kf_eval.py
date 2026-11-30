"""Phase 6: the matching rule on single-keyframe cluster sets (no window duplication), with real persistence values.

Per same-direction revisit query q (database keyframe k = reference-nearest, to isolate the matching rule from retrieval): transform = verify_bev on the W7
centroid sets of the place-recognition cache followed by refine_transform on the keyframe sets (positions only).  Then
  - match_clusters (guideline rule, cos > 0.7, 2 m, persistence > 0.4) and the ablations: centroid only, centroid + persistence, descriptor shuffled;
  - label-free precision of the descriptor term: 1 - accepted(shuffled database descriptors) / accepted(real), at several cosine thresholds;
  - the same for persistence classes (>= 0.6, >= 0.8 for both clusters).
The estimate counts any descriptor-similar neighbour as explained, so it bounds object identity from above.

usage: PYTHONPATH=. python experiments/phase6/cluster_match_kf_eval.py --repo . --kf <kfsets dir> --cache <w7cache dir> --pair 0 --n 60
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from core.descriptors.place_recognition import verify_bev
from core.fusion.cluster_matching import ClusterSet, apply, match_clusters, refine_transform

spec = importlib.util.spec_from_file_location("centroid_verify_eval", Path(__file__).resolve().parents[1] / "phase5/centroid_verify_eval.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
lde = cv.lde
THR = (0.5, 0.6, 0.7, 0.8, 0.9)


def kf_set(z, i):
    a, b = z["off"][i], z["off"][i + 1]
    f, n = z["frozen"][a:b].astype(np.float32), z["new"][a:b].astype(np.float32)
    d = np.concatenate([f, n], 1) / np.sqrt(2)                         # cosine of the concatenation = mean of the two cosines
    return z["cent"][a:b, :2], d, z["pers"][a:b]


def centred(z, key):
    x = z[key].astype(np.float32)
    x = x - x.mean(0)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--kf", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pair", type=int, required=True)
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    repo = a.repo.resolve()
    A, B = cv.PAIRS[a.pair]
    ZA, ZB = dict(np.load(a.kf / f"kf_{A}.npz")), dict(np.load(a.kf / f"kf_{B}.npz"))
    for Z in (ZA, ZB):                                                  # per-session mean-centring of the descriptors (label-free)
        Z["frozen"], Z["new"] = centred(Z, "frozen"), centred(Z, "new")
    WA, WB = np.load(a.cache / f"{A}.npz"), np.load(a.cache / f"{B}.npz")
    g = lambda s: np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
    ga, gb = g(A), g(B)
    dd = np.linalg.norm(ga["xy"][:, None] - gb["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (gb["yaw"][nn] - ga["yaw"])))))
    qs = np.flatnonzero((dd.min(1) <= 5.0) & (rel < 45))
    qs = qs[:: max(1, len(qs) // a.n)][: a.n]
    rng = np.random.default_rng(0)
    cnt = {"gated": 0, "gated_pers": 0, **{f"real_{t}": 0 for t in THR}, **{f"shuf_{t}": 0 for t in THR}, **{f"real6_{t}": 0 for t in THR}, **{f"shuf6_{t}": 0 for t in THR}}
    n_rule, n_cent, per_cluster, nclu = 0, 0, [], []
    for q in qs:
        k = int(nn[q])
        wa, wb = WA["cent"][WA["off"][q] : WA["off"][q + 1], :2], WB["cent"][WB["off"][k] : WB["off"][k + 1], :2]
        xa, da, pa = kf_set(ZA, q)
        xb, db, pb = kf_set(ZB, k)
        if len(wa) < 30 or len(wb) < 30 or len(xa) < 10 or len(xb) < 10:
            continue
        _, T0 = verify_bev(wa, wb)
        T = refine_transform(wa, wb, T0)
        T = refine_transform(xa, xb, T, trim=3.0, iters=10, min_pairs=10)
        nclu.append(len(xa))
        pairs = cKDTree(xb).query_ball_point(apply(T, xa), 2.0)
        ia = np.array([i for i, js in enumerate(pairs) for _ in js], np.int64)
        ib = np.array([j for js in pairs for j in js], np.int64)
        per_cluster.append(len(ia) / len(xa))
        n_cent += len(ia)
        if len(ia):
            cnt["gated"] += len(ia)
            perm = rng.permutation(len(xb))
            c_real = (da[ia] * db[ib]).sum(1)
            c_shuf = (da[ia] * db[perm[ib]]).sum(1)
            both6 = (pa[ia] >= 0.6) & (pb[ib] >= 0.6)
            cnt["gated_pers"] += int(both6.sum())
            for t in THR:
                cnt[f"real_{t}"] += int((c_real > t).sum())
                cnt[f"shuf_{t}"] += int((c_shuf > t).sum())
                cnt[f"real6_{t}"] += int(((c_real > t) & both6).sum())
                cnt[f"shuf6_{t}"] += int(((c_shuf > t) & both6).sum())
        n_rule += len(match_clusters(ClusterSet(xa, da, pa), ClusterSet(xb, db, pb), T))
    pr = lambda r, s: round(1 - cnt[s] / cnt[r], 3) if cnt[r] else None
    out = {"pair": f"{A[4:9]}->{B[4:9]}", "queries": len(nclu), "clusters_per_keyframe_median": float(np.median(nclu)),
           "gated_candidates_per_cluster_median": round(float(np.median(per_cluster)), 2), "gated_pairs": cnt["gated"], "one_to_one_matches_guideline_rule": n_rule,
           "one_to_one_matches_per_query": round(n_rule / len(nclu), 1),
           "by_threshold": {str(t): {"accepted": cnt[f"real_{t}"], "precision_est": pr(f"real_{t}", f"shuf_{t}"), "share_of_gated": round(cnt[f"real_{t}"] / cnt["gated"], 3),
                                      "precision_est_both_persistence>=0.6": pr(f"real6_{t}", f"shuf6_{t}")} for t in THR}}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
