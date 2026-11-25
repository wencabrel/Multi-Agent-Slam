"""Fix F2 (no ground truth): trajectory-consistent verification of registration matches.

Design: docs/design/p5_snail_prototype.md, "Fix attempt F2" (pre-registered). Inputs: REG scores and
registered transforms (F1c, <variant>_reg) and each session's OWN odometry (odometry.npz, relative
to its first keyframe). For candidate (q, c) with registered transform x_c = R(theta) x_q + s,
predict where q-i (i < W) falls in c's session, take the nearest database keyframe j, and count
score(q-i, j) only if the registered transform of (q-i, j) agrees with the prediction within
TOL_DEG and TOL_M. F2 score = mean over available i; re-ranks the top-K REG candidates.

F8 (--chain, real odometry; pre-registered, Limit 1 step 2): measured prediction error = anchor
rotation lever arm + gradual odometry heading drift, which a wider radius cannot absorb. Each hop is
predicted from the last VERIFIED match (re-anchored on that match's registration), with its own
rotation correction delta in [-DELTA_DEG, DELTA_DEG]; tolerance --tol-m comes from same-direction
calibration pairs (never from the pairs being judged).

usage: python -I .../f2_verify.py --repo . --variant win150c100 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

W, TOL_DEG, TOL_M, TOPK = 6, 10.0, 5.0, 20
DELTA_DEG, DELTA_STEP = 4.0, 0.5  # F8 per-hop rotation correction grid
_d = np.radians(np.arange(-DELTA_DEG, DELTA_DEG + 1e-9, DELTA_STEP))
DELTAS = _d[np.argsort(np.abs(_d), kind="stable")]  # F11: ordered by |delta| (ties -> smallest)


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def f2_scores(
    score, rot_deg, shift, oq, od, topk=TOPK, w=W, step=1, symmetric=False, anchor=None, delta=False
):
    """score [Nq, Nd] = 1 - REG distance; rot_deg [Nq, Nd]; shift [Nq, Nd, 2] (m);
    oq/od: dict xy [N, 2], yaw [N] (own odometry). -> F2 score matrix (0 outside top-k)."""
    nq, nd = score.shape
    out = np.full_like(score, -np.inf)  # unverified entries rank last (z-scores can be negative)
    cand = np.argsort(-score, axis=1)[:, :topk]
    tq, pq, td, pd = oq["xy"], oq["yaw"], od["xy"], od["yaw"]
    for q in range(nq):
        for t, c in enumerate(cand[q]):
            th = np.radians(rot_deg[q, c])
            sh_a = shift[q, c]
            if anchor is not None:  # F10: refined anchor pose (same candidate set, checked below)
                assert anchor["cand"][q, t] == c
                th, sh_a = np.radians(anchor["rot_deg"][q, t]), anchor["shift_m"][q, t]
            # F9 (symmetric): past AND future terms of the query session (offline consensus mapping)
            offs = [i * step for i in range(w)] + ([-i * step for i in range(1, w)] if symmetric else [])
            best = None
            # F11: one common rotation correction about the anchor, chosen by consensus (number of
            # consistent terms), ties -> smallest |delta|; DELTAS is ordered by |delta|.
            for d in DELTAS if delta else (0.0,):
                terms, n_ok, j0 = [], 0, c
                for i, off in enumerate(offs):
                    k = q - off  # step > 1: independent terms (F6)
                    if k < 0 or k >= nq:
                        continue
                    y = rot(-pq[q]) @ (tq[k] - tq[q])  # q-i origin in q's local frame
                    z = rot(th + d) @ y + sh_a  # in c's local frame
                    wpos = rot(pd[c]) @ z + td[c]  # in d's session frame
                    j = int(np.argmin(np.linalg.norm(td - wpos, axis=1)))
                    s_pred = rot(-pd[j]) @ (wpos - td[j])
                    th_pred = np.degrees(th + d + pq[k] - pq[q] + pd[c] - pd[j])
                    ok = (
                        abs(wrap_deg(rot_deg[k, j] - th_pred)) <= TOL_DEG
                        and np.linalg.norm(shift[k, j] - s_pred) <= TOL_M
                    )
                    terms.append(score[k, j] if ok else 0.0)
                    n_ok += ok
                    if i == 0:
                        j0 = j  # the database keyframe this verified hypothesis places q at
                if best is None or n_ok > best[0]:
                    best = (n_ok, terms, j0)
            _, terms, j0 = best
            # Assign the score to the PREDICTED location j0, not to the candidate c: neighbouring
            # candidates whose transforms point to the same place tie, and the place they point to
            # is the answer (bug found on the same-direction S->D trace, 2026-11-25).
            out[q, j0] = max(out[q, j0], np.mean(terms))
    return out


def f8_scores(score, rot_deg, shift, oq, od, tol_m, topk=TOPK, w=W, step=30):
    """Chained, rotation-corrected verification (F8). Same inputs/outputs as f2_scores."""
    nq, nd = score.shape
    out = np.full_like(score, -np.inf)
    cand = np.argsort(-score, axis=1)[:, :topk]
    tq, pq, td, pd = oq["xy"], oq["yaw"], od["xy"], od["yaw"]
    deltas = np.radians(np.arange(-DELTA_DEG, DELTA_DEG + 1e-9, DELTA_STEP))
    for q in range(nq):
        for c in cand[q]:
            aq, ad, th, sh = q, c, np.radians(rot_deg[q, c]), shift[q, c]  # current anchor
            terms, j0 = [], c
            for i in range(w):
                k = q - i * step
                if k < 0:
                    break
                ds = np.zeros(1) if i == 0 else deltas
                y = rot(-pq[aq]) @ (tq[k] - tq[aq])
                c_, s_ = np.cos(th + ds), np.sin(th + ds)
                z = np.stack([c_ * y[0] - s_ * y[1], s_ * y[0] + c_ * y[1]], 1) + sh  # [nD, 2]
                wpos = z @ rot(pd[ad]).T + td[ad]
                js = np.argmin(((td[None] - wpos[:, None]) ** 2).sum(-1), axis=1)
                if i == 0:
                    j0 = int(js[0])
                best = None
                for d, wp, j in zip(ds, wpos, js):
                    s_pred = rot(-pd[j]) @ (wp - td[j])
                    th_pred = np.degrees(th + d + pq[k] - pq[aq] + pd[ad] - pd[j])
                    if (
                        abs(wrap_deg(rot_deg[k, j] - th_pred)) <= TOL_DEG
                        and np.linalg.norm(shift[k, j] - s_pred) <= tol_m
                        and (best is None or score[k, j] > score[k, best])
                    ):
                        best = int(j)
                if best is None:
                    terms.append(0.0)
                else:
                    terms.append(score[k, best])
                    aq, ad, th, sh = k, best, np.radians(rot_deg[k, best]), shift[k, best]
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
    ap.add_argument("--symmetric", action="store_true", help="F9: past and future terms")
    ap.add_argument("--refined", action="store_true", help="F10: refined anchors (f10_refine.py)")
    ap.add_argument("--delta", action="store_true", help="F11: common rotation correction")
    ap.add_argument("--chain", action="store_true", help="F8: chained, rotation-corrected hops")
    ap.add_argument("--tol-m", type=float, default=TOL_M, help="F8 position tolerance (calibrated)")
    a = ap.parse_args()
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src, reg = root / a.variant, root / f"{a.variant}_reg"
    dst = root / (
        f"{a.variant}_f8"
        if a.chain
        else f"{a.variant}_f11"
        if a.delta
        else f"{a.variant}_f10"
        if a.refined
        else f"{a.variant}_f9"
        if a.symmetric
        else f"{a.variant}_f6"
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
        args = (score, rp["rot_deg"], rp["shift_cells"].astype(float), oq, od)
        if a.chain:
            f2 = f8_scores(*args, tol_m=a.tol_m, w=a.w, step=a.step)
        else:
            anc = dict(np.load(reg / f"refpose_{qn}__{dn}.npz")) if a.refined else None
            f2 = f2_scores(
                *args, w=a.w, step=a.step, symmetric=a.symmetric, anchor=anc, delta=a.delta
            )
        np.savez_compressed(
            dst / f"dist_{qn}__{dn}.npz",
            **{("REG_F8" if a.chain else "REG_F11" if a.delta else "REG_F10" if a.refined else "REG_F9" if a.symmetric else "REG_F6" if a.step > 1 else "REG_F5" if a.calibrated else "REG_F2"): 1.0 - f2},
        )
        print(json.dumps({"variant": dst.name, "pair": pr}), flush=True)


if __name__ == "__main__":
    main()
