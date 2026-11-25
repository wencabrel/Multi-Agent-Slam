"""Fix F2 (no ground truth): trajectory-consistent verification of registration matches.

Design: docs/design/p5_snail_prototype.md, "Fix attempt F2" (pre-registered). Inputs: REG scores and
registered transforms (F1c, <variant>_reg) and each session's OWN odometry (odometry.npz, relative
to its first keyframe). For candidate (q, c) with registered transform x_c = R(theta) x_q + s,
predict where q-i (i < W) falls in c's session, take the nearest database keyframe j, and count
score(q-i, j) only if the registered transform of (q-i, j) agrees with the prediction within
TOL_DEG and TOL_M. F2 score = mean over available i; re-ranks the top-K REG candidates.

usage: python -I .../f2_verify.py --repo . --variant win150c100 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

W, TOL_DEG, TOL_M, TOPK = 6, 10.0, 5.0, 20


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def f2_scores(score, rot_deg, shift, oq, od, topk=TOPK, w=W, step=1):
    """score [Nq, Nd] = 1 - REG distance; rot_deg [Nq, Nd]; shift [Nq, Nd, 2] (m);
    oq/od: dict xy [N, 2], yaw [N] (own odometry). -> F2 score matrix (0 outside top-k)."""
    nq, nd = score.shape
    out = np.full_like(score, -np.inf)  # unverified entries rank last (z-scores can be negative)
    cand = np.argsort(-score, axis=1)[:, :topk]
    tq, pq, td, pd = oq["xy"], oq["yaw"], od["xy"], od["yaw"]
    for q in range(nq):
        for c in cand[q]:
            th = np.radians(rot_deg[q, c])
            terms, j0 = [], c
            for i in range(w):
                k = q - i * step  # step > 1: independent terms (F6)
                if k < 0:
                    break
                y = rot(-pq[q]) @ (tq[k] - tq[q])  # q-i origin in q's local frame
                z = rot(th) @ y + shift[q, c]  # in c's local frame
                wpos = rot(pd[c]) @ z + td[c]  # in d's session frame
                j = int(np.argmin(np.linalg.norm(td - wpos, axis=1)))
                s_pred = rot(-pd[j]) @ (wpos - td[j])
                th_pred = np.degrees(th + pq[k] - pq[q] + pd[c] - pd[j])
                ok = (
                    abs(wrap_deg(rot_deg[k, j] - th_pred)) <= TOL_DEG
                    and np.linalg.norm(shift[k, j] - s_pred) <= TOL_M
                )
                terms.append(score[k, j] if ok else 0.0)
                if i == 0:
                    j0 = j  # the database keyframe this verified hypothesis places q at
            # Assign the score to the PREDICTED location j0, not to the candidate c: neighbouring
            # candidates whose transforms point to the same place tie, and the place they point to
            # is the answer (bug found on the same-direction S->D trace, 2026-11-25).
            out[q, j0] = max(out[q, j0], np.mean(terms))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--calibrated", action="store_true", help="F5: use F4 calibrated scores")
    ap.add_argument("--step", type=int, default=1, help="F6: keyframes between terms")
    ap.add_argument("--w", type=int, default=W)
    a = ap.parse_args()
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src, reg = root / a.variant, root / f"{a.variant}_reg"
    dst = root / (
        f"{a.variant}_f6"
        if a.step > 1
        else f"{a.variant}_f5" if a.calibrated else f"{a.variant}_f2"
    )
    dst.mkdir(exist_ok=True)
    for pr in a.pairs:
        qn, dn = pr.split(":")
        for n in (qn, dn):
            if not (dst / n).exists():
                os.symlink(src / n, dst / n)
        if a.calibrated:  # F5: calibrated z-scores from F4
            score = -np.load(root / f"{a.variant}_f4" / f"dist_{qn}__{dn}.npz")["REG_CAL"]
        else:
            score = 1.0 - np.load(reg / f"dist_{qn}__{dn}.npz")["REG"]
        rp = np.load(reg / f"regpose_{qn}__{dn}.npz")
        oq, od = np.load(src / qn / "odometry.npz"), np.load(src / dn / "odometry.npz")
        f2 = f2_scores(
            score, rp["rot_deg"], rp["shift_cells"].astype(float), oq, od, w=a.w, step=a.step
        )
        np.savez_compressed(
            dst / f"dist_{qn}__{dn}.npz",
            **{("REG_F6" if a.step > 1 else "REG_F5" if a.calibrated else "REG_F2"): 1.0 - f2},
        )
        print(json.dumps({"variant": dst.name, "pair": pr}), flush=True)


if __name__ == "__main__":
    main()
