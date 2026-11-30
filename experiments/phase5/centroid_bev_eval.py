"""Phase 5, step 5.5: descriptor-free verification of place candidates by rotation-scan FFT correlation of persistent-cluster centroid maps (reference scores only).

Why: matching centroids by learned descriptor (centroid_verify_eval.py) works same-direction (localised 0.98-0.99) but not on opposite passes (0.01): clusters
seen from the other side do not match in descriptor space.  Centroid POSITIONS of static structure do not depend on the viewing side, so the candidates are
registered by geometry alone (core.descriptors.place_recognition.verify_bev).  Retrieval: top-K by the fused W7 ring distance; each candidate is registered,
the best correlation wins, and the query position implied by the transform is compared with the reference (<= 10 m = correct).  The false-positive rate is
over ALL query keyframes (revisit or not) at a correlation threshold.

usage: PYTHONPATH=. python experiments/phase5/centroid_bev_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache> --pair 2 [--k 100]
(the cache is written by centroid_verify_eval.py)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.descriptors.place_recognition import verify_bev

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("centroid_verify_eval", HERE / "centroid_verify_eval.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
lde, R2 = cv.lde, cv.R2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pair", type=int, required=True)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--cap", type=int, default=0, help="centroids kept per keyframe (0 = all); a random subset of 7*cap of the W7 window (the cache does not hold the per-cluster persistence)")
    a = ap.parse_args()
    repo = a.repo.resolve()
    A, B = cv.PAIRS[a.pair]
    SA, SB = np.load(a.cache / f"{A}.npz"), np.load(a.cache / f"{B}.npz")
    oa, ob, ca, cb = SA["off"], SB["off"], SA["cent"][:, :2], SB["cent"][:, :2]
    E = cv.cpe.pae.tcd.inv._livox_extrinsic(repo)
    psiE, Et = float(np.arctan2(E[1, 0], E[0, 0])), E[:2, 3]
    g = lambda s: np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
    ga, gb = g(A), g(B)
    D = np.load(repo / "outputs/p5_snail/variants" / a.variant / f"dist_{A}__{B}.npz")["FUSED_W7"]
    dd = np.linalg.norm(ga["xy"][:, None] - gb["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (gb["yaw"][nn] - ga["yaw"])))))
    cls = np.where(rel < 45, "same", np.where(rel > 135, "opp", "other"))
    rev = dd.min(1) <= 10.0
    n = len(D)
    rng = np.random.default_rng(0)

    def win(c, o, i):
        x = c[o[i] : o[i + 1]]
        return x if not a.cap or len(x) <= 7 * a.cap else x[rng.choice(len(x), 7 * a.cap, replace=False)]

    score, err, top1 = np.zeros(n), np.zeros(n), np.zeros(n)
    for q in range(n):
        cand = np.argsort(D[q])[: a.k]
        best = (-1.0, 0, None)
        for k in cand:
            s, T = verify_bev(win(ca, oa, q), win(cb, ob, k))
            if s > best[0]:
                best = (s, k, T)
        s, k, T = best
        est = gb["xy"][k] + R2(gb["yaw"][k]) @ (R2(psiE) @ T[:2, 2] + Et)
        score[q], err[q] = s, np.linalg.norm(est - (ga["xy"][q] + R2(ga["yaw"][q]) @ Et))
        top1[q] = np.linalg.norm(gb["xy"][cand[0]] - ga["xy"][q])
    ok = err <= 10
    out = {"pair": f"{A[4:9]}->{B[4:9]}", "k": a.k, "cap_per_keyframe": a.cap, "bytes_per_keyframe_fp16_xy_plus_ring": (a.cap or 634) * 4 + 360}
    for c in ("same", "opp"):
        sel = rev & (cls == c)
        if sel.any():
            out[c] = {"n": int(sel.sum()), "ring_top1": round(float((top1[sel] <= 10).mean()), 3), "localised": round(float(ok[sel].mean()), 3),
                      "median_err_m": round(float(np.median(err[sel])), 1), "score_true_median": round(float(np.median(score[sel & ok])), 3) if (sel & ok).any() else None}
    out["score_wrong_median"] = round(float(np.median(score[~ok])), 3)
    fp = {}
    for t in np.round(np.arange(0.5, 1.0, 0.05), 2):
        acc = score >= t
        fp[float(t)] = {"accepted": int(acc.sum()), "fp_rate": round(float((~ok[acc]).mean()), 3) if acc.any() else None,
                        "recall_over_revisits": round(float((acc & ok & rev).sum() / rev.sum()), 3)}
    out["accept_by_correlation"] = fp
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
