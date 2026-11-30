"""Phase 6: how much does the descriptor term of the matching rule add, and is cos > 0.7 supported?  (reference only to pick the correct database keyframe)

Per query keyframe with a same-direction revisit, the database keyframe is the reference-nearest one (isolates the matching rule from retrieval).  The transform is
verify_bev followed by refine_transform (positions only).  Pairs within 2 m after the transform are the centroid-gated pairs.  A label-free precision estimate for
the descriptor threshold t: shuffling the database descriptors breaks any true correspondence, so accepted(shuffled, t) estimates the accepted pairs that are
chance; precision(t) = 1 - accepted_shuffled(t) / accepted_real(t).  Descriptor = mean of the frozen-encoder and head cosines (per-session mean-centred).

usage: PYTHONPATH=. python experiments/phase6/cluster_match_eval.py --repo . --cache <w7cache dir> --pair 0 --n 40
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from core.descriptors.place_recognition import verify_bev
from core.fusion.cluster_matching import apply, refine_transform

spec = importlib.util.spec_from_file_location("centroid_verify_eval", Path(__file__).resolve().parents[1] / "phase5/centroid_verify_eval.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
lde = cv.lde
THRESHOLDS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pair", type=int, required=True)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    repo = a.repo.resolve()
    A, B = cv.PAIRS[a.pair]
    SA, SB = cv.load(a.cache, A), cv.load(a.cache, B)
    g = lambda s: np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
    ga, gb = g(A), g(B)
    dd = np.linalg.norm(ga["xy"][:, None] - gb["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (gb["yaw"][nn] - ga["yaw"])))))
    qs = np.flatnonzero((dd.min(1) <= 5.0) & (rel < 45))
    qs = qs[:: max(1, len(qs) // a.n)][: a.n]
    rng = np.random.default_rng(0)
    real = {t: 0 for t in THRESHOLDS}
    shuf = {t: 0 for t in THRESHOLDS}
    gated, shift = 0, []
    for q in qs:
        k = int(nn[q])
        xa, fa, na = cv.sets(SA, q)
        xb, fb, nb = cv.sets(SB, k)
        if len(xa) < 30 or len(xb) < 30:
            continue
        _, T0 = verify_bev(xa, xb)
        T = refine_transform(xa, xb, T0)
        shift.append(float(np.linalg.norm(T[:2, 2] - T0[:2, 2])))
        pairs = cKDTree(xb).query_ball_point(apply(T, xa), 2.0)
        ia = np.array([i for i, js in enumerate(pairs) for _ in js], np.int64)
        ib = np.array([j for js in pairs for j in js], np.int64)
        if not len(ia):
            continue
        gated += len(ia)
        ia_t, ib_t = torch.from_numpy(ia).cuda(), torch.from_numpy(ib).cuda()
        perm = torch.from_numpy(rng.permutation(len(xb))).cuda()
        cos = lambda idx: ((fa[ia_t] * fb[idx]).sum(1).float() + (na[ia_t] * nb[idx]).sum(1).float()) / 2
        c_real, c_shuf = cos(ib_t).cpu().numpy(), cos(perm[ib_t]).cpu().numpy()
        for t in THRESHOLDS:
            real[t] += int((c_real > t).sum())
            shuf[t] += int((c_shuf > t).sum())
    out = {"pair": f"{A[4:9]}->{B[4:9]}", "queries": len(shift), "median_refine_shift_m": round(float(np.median(shift)), 2), "centroid_gated_pairs": gated,
           "by_threshold": {str(t): {"accepted": real[t], "accepted_shuffled": shuf[t], "precision_est": round(1 - shuf[t] / real[t], 3) if real[t] else None,
                                      "share_of_gated": round(real[t] / gated, 3)} for t in THRESHOLDS}}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
