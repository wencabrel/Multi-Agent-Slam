"""Phase 5, step 5.5: false-positive control of the descriptor-free verification by agreement between candidates (reference scores only).

For each query the top-K candidates (fused W7 ring distance) are registered by verify_bev; the N best by correlation each imply a position of the query in the
DATABASE session's own odometry frame (no reference).  agreement = number of those N whose implied positions lie within AGREE_M of the best candidate's.
A correct place makes neighbouring candidates (windows overlap) imply the same position; a wrong one does not.  Writes per-query (score, agreement, error vs the
reference, revisit flag) and sweeps the accept rule (score >= t and agreement >= m).

usage: PYTHONPATH=. python experiments/phase5/centroid_consistency_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <dir> --pair 2 --out <npz>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from core.descriptors.place_recognition import verify_bev

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("centroid_verify_eval", HERE / "centroid_verify_eval.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
lde, R2 = cv.lde, cv.R2
N_BEST, AGREE_M = 5, 10.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pair", type=int, required=True)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    A, B = cv.PAIRS[a.pair]
    SA, SB = np.load(a.cache / f"{A}.npz"), np.load(a.cache / f"{B}.npz")
    LB = np.load(a.cache / f"light_{B}.npz")
    oa, ob, ca, cb = SA["off"], SB["off"], SA["cent"][:, :2], SB["cent"][:, :2]
    E = cv.cpe.pae.tcd.inv._livox_extrinsic(repo)
    psiE, Et = float(np.arctan2(E[1, 0], E[0, 0])), E[:2, 3]
    g = lambda s: np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
    ga, gb = g(A), g(B)
    D = np.load(repo / "outputs/p5_snail/variants" / a.variant / f"dist_{A}__{B}.npz")["FUSED_W7"]
    dd = np.linalg.norm(ga["xy"][:, None] - gb["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (gb["yaw"][nn] - ga["yaw"])))))
    cls = np.where(rel < 45, 0, np.where(rel > 135, 1, 2))
    n = len(D)
    score, agree, err, impl = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for q in range(n):
        res = []
        for k in np.argsort(D[q])[: a.k]:
            s, T = verify_bev(ca[oa[q] : oa[q + 1]], cb[ob[k] : ob[k + 1]])
            t3 = np.array([T[0, 2], T[1, 2], 0.0])
            res.append((s, LB["p"][k][:2] + (LB["R"][k] @ t3)[:2], k, T))
        res.sort(key=lambda r: -r[0])
        s, w, k, T = res[0]
        agree[q] = sum(np.linalg.norm(r[1] - w) <= AGREE_M for r in res[:N_BEST])
        score[q] = s
        est = gb["xy"][k] + R2(gb["yaw"][k]) @ (R2(psiE) @ T[:2, 2] + Et)
        err[q] = np.linalg.norm(est - (ga["xy"][q] + R2(ga["yaw"][q]) @ Et))
    np.savez(a.out, score=score, agree=agree, err=err, rev=dd.min(1) <= 10.0, cls=cls)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
