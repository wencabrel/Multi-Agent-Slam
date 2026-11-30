"""Phase 6: persistent clusters vs raw points at EQUAL bytes per keyframe (ablation (a) of the guideline: remove the cluster representation).

Per keyframe each session shares M items of 4 bytes (x, y in fp16): M persistent-cluster centroids (random subset of the keyframe's persistent clusters) or M raw
radar points (random subset of the same window's points, cluster membership ignored).  The place candidates (top-30 of the fused W7 ring distance), the verifier
(verify_bev + refine_transform) and the acceptance rule (correlation >= 0.6, >= 4 of 5 candidates agreeing) are identical; only the payload differs.
Constraints for the pair (A -> B) are written to <out>/constraints_<method>_<M>_<A>__<B>.npz.

usage: PYTHONPATH=. python experiments/phase6/payload_compare.py --repo . --variant az30_rio_win150c100_ctrS --light <w7cache> --pts <ptsets> --out <dir> --pair 0 --caps 32 64 128
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from core.descriptors.place_recognition import verify_bev
from core.fusion.cluster_matching import refine_transform

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("centroid_verify_eval", HERE.parent / "phase5/centroid_verify_eval.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
lde, cpe = cv.lde, cv.cpe
PAIRS = [("loop1", "loop2"), ("loop2", "loop1"), ("loop1", "loop3"), ("loop3", "loop1"), ("loop2", "loop3"), ("loop3", "loop2")]
K_CAND, SCORE_MIN, AGREE_MIN, N_BEST, AGREE_M = 30, 0.6, 4, 5, 10.0
W7 = cpe.WINDOWS["W7"]


def windows_clusters(L, cap):
    rng = np.random.default_rng(0)
    n = len(L["off"]) - 1
    sets = []
    for j in range(n):
        idx = np.arange(L["off"][j], L["off"][j + 1])
        if len(idx) > cap:
            idx = idx[rng.permutation(len(idx))[:cap]]
        sets.append(idx)
    out = []
    for i in range(n):
        Ri, pi = L["R"][i], L["p"][i]
        w = []
        for o in W7:
            j = i + 5 * o
            if 0 <= j < n and len(sets[j]):
                w.append((((L["cent"][sets[j]] @ L["R"][j].T + L["p"][j]) - pi) @ Ri)[:, :2])
        out.append(np.concatenate(w) if w else np.zeros((0, 2)))
    return out


def windows_points(Pz, cap):
    n = len(Pz["cnt"])
    out = []
    for i in range(n):
        Ri, pi = Pz["R"][i], Pz["p"][i]
        w = []
        for o in W7:
            j = i + 5 * o
            if 0 <= j < n and Pz["cnt"][j]:
                pts = Pz["pts"][j, : min(cap, Pz["cnt"][j])]
                w.append((((pts @ Pz["R"][j].T + Pz["p"][j]) - pi) @ Ri)[:, :2])
        out.append(np.concatenate(w) if w else np.zeros((0, 2)))
    return out


def constraints(WA, WB, D, LB):
    """the best candidate of EVERY query with its features; the acceptance rule is applied afterwards (payload_compare_fuse.py):
    score = correlation peak; contrast = (score - median of the 30 candidates) / (1.4826 MAD), invariant to the point density; agree = candidates of the 5 best implying
    the same query position within AGREE_M in the database odometry frame."""
    out = []
    for q in range(len(D)):
        wa = WA[q]
        res = []
        for k in np.argsort(D[q])[:K_CAND]:
            s, T = verify_bev(wa, WB[k])
            t3 = np.array([T[0, 2], T[1, 2], 0.0])
            res.append((s, LB["p"][k][:2] + (LB["R"][k] @ t3)[:2], int(k), T))
        sc = np.array([r[0] for r in res])
        res.sort(key=lambda r: -r[0])
        s, w, k, T = res[0]
        contrast = (s - np.median(sc)) / (1.4826 * np.median(np.abs(sc - np.median(sc))) + 1e-6)
        agree = int(sum(np.linalg.norm(r[1] - w) <= AGREE_M for r in res[:N_BEST]))
        T = refine_transform(wa, WB[k], T)
        out.append((q, k, np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])]), float(s), float(contrast), agree))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--light", type=Path, required=True)
    ap.add_argument("--pts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pair", type=int, required=True)
    ap.add_argument("--caps", type=int, nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["clusters", "points"])
    a = ap.parse_args()
    repo = a.repo.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    A, B = PAIRS[a.pair]
    sA, sB = f"ntu_{A}_oculii", f"ntu_{B}_oculii"
    LA, LB = dict(np.load(a.light / f"light_{sA}.npz")), dict(np.load(a.light / f"light_{sB}.npz"))
    PA, PB = dict(np.load(a.pts / f"pts_{sA}.npz")), dict(np.load(a.pts / f"pts_{sB}.npz"))
    D = np.load(repo / "outputs/p5_snail/variants" / a.variant / f"dist_{sA}__{sB}.npz")["FUSED_W7"]
    for cap in a.caps:
        for method in a.methods:
            f = a.out / f"constraints_{method}_{cap}_{A}__{B}.npz"
            if f.exists():
                continue
            WA, WB = (windows_clusters(LA, cap), windows_clusters(LB, cap)) if method == "clusters" else (windows_points(PA, cap), windows_points(PB, cap))
            cons = constraints(WA, WB, D, LB)
            np.savez(f, q=[c[0] for c in cons], k=[c[1] for c in cons], z=np.array([c[2] for c in cons]).reshape(-1, 3), s=[c[3] for c in cons], contrast=[c[4] for c in cons], agree=[c[5] for c in cons])
            print(f"{A}->{B} {method} M={cap}: {len(cons)} queries, median score {np.median([c[3] for c in cons]):.2f}, median contrast {np.median([c[4] for c in cons]):.1f}", flush=True)


if __name__ == "__main__":
    main()
