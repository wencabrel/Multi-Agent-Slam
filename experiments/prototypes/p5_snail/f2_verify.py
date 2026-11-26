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
LOCAL_SLOPE, LOCAL_PAD = 1.5, 5  # F15: trajectory-local association window (keyframes)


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


def f12_scores(score, rot_deg, shift, oq, od, pool, topk=TOPK, w=W, step=30, anchor=None, local=False):
    """F12 (Limit 2) with F12b localisation: F11 scoring (symmetric terms, common delta by consensus, refined anchors) where
    query q also evaluates the top-k anchors of every query k with |k - q| <= pool, transported to q
    by q's own odometry. pool=0 is F11 exactly. Vectorised over hypotheses, deltas and terms."""
    nq, nd = score.shape
    out = np.full_like(score, -np.inf)
    cand = np.argsort(-score, axis=1)[:, :topk]
    if anchor is not None:
        assert np.array_equal(anchor["cand"], cand)
        a_rot, a_sh = np.radians(anchor["rot_deg"]), anchor["shift_m"]
    else:
        a_rot = np.radians(np.take_along_axis(rot_deg, cand, 1))
        a_sh = shift[np.arange(nq)[:, None], cand]
    tq, pq, td, pd = oq["xy"], oq["yaw"], od["xy"], od["yaw"]
    offs = np.array([i * step for i in range(w)] + [-i * step for i in range(1, w)])
    dl = DELTAS[None, :, None]
    jidx = np.arange(nd)
    for q in range(nq):
        kk = q - offs
        kk = kk[(kk >= 0) & (kk < nq)]  # term queries (offs[0] = 0 -> kk[0] = q)
        ks = np.arange(max(0, q - pool), min(nq, q + pool + 1))
        hk, ht = np.repeat(ks, cand.shape[1]), np.tile(np.arange(cand.shape[1]), len(ks))
        c, th, sh = cand[hk, ht], a_rot[hk, ht], a_sh[hk, ht]  # [H]
        d = tq[kk][None] - tq[hk][:, None]  # [H, T, 2] term origins relative to the anchor query
        ck, sk = np.cos(pq[hk])[:, None], np.sin(pq[hk])[:, None]
        y0, y1 = ck * d[..., 0] + sk * d[..., 1], -sk * d[..., 0] + ck * d[..., 1]  # in k's frame
        a = th[:, None, None] + dl  # [H, D, 1]
        ca, sa = np.cos(a), np.sin(a)
        z0 = ca * y0[:, None] - sa * y1[:, None] + sh[:, 0, None, None]  # [H, D, T] in c's frame
        z1 = sa * y0[:, None] + ca * y1[:, None] + sh[:, 1, None, None]
        cc, sc = np.cos(pd[c])[:, None, None], np.sin(pd[c])[:, None, None]
        w0 = cc * z0 - sc * z1 + td[c, 0, None, None]
        w1 = sc * z0 + cc * z1 + td[c, 1, None, None]  # session-frame prediction
        d2 = (w0[..., None] - td[:, 0]) ** 2 + (w1[..., None] - td[:, 1]) ** 2  # [H, D, T, Nd]
        if local:
            # F15: odometry is valid only locally along each trajectory (D drifts ~108 m over its
            # 4.5 km loop, so its start and end coincide in its own frame). Keyframes are every
            # 10 m of path in both sessions: a prediction from anchor c may only snap to database
            # keyframes within LOCAL_SLOPE * |kk - k| + LOCAL_PAD keyframes of c along the path.
            win = LOCAL_SLOPE * np.abs(kk[None, :] - hk[:, None]) + LOCAL_PAD  # [H, T]
            far = np.abs(jidx[None, None, :] - c[:, None, None]) > win[..., None]  # [H, T, Nd]
            d2 = np.where(far[:, None], np.inf, d2)
        j = np.argmin(d2, axis=-1)
        e0, e1 = w0 - td[j, 0], w1 - td[j, 1]
        cj, sj = np.cos(pd[j]), np.sin(pd[j])
        sp0, sp1 = cj * e0 + sj * e1, -sj * e0 + cj * e1  # predicted shift in j's frame
        th_pred = np.degrees(a + pq[kk] - pq[hk][:, None, None] + pd[c][:, None, None] - pd[j])
        K = np.broadcast_to(kk, j.shape)
        ok = (np.abs(wrap_deg(rot_deg[K, j] - th_pred)) <= TOL_DEG) & (
            np.hypot(shift[K, j, 0] - sp0, shift[K, j, 1] - sp1) <= TOL_M
        )
        bd = np.argmax(ok.sum(-1), axis=1)  # first max over deltas ordered by |delta| (= F11 ties)
        h = np.arange(len(hk))
        val = np.where(ok[h, bd], score[K[h, bd], j[h, bd]], 0.0).mean(-1)
        j0 = j[h, bd, 0]
        # F12c: a transported hypothesis may place q only where q's OWN registration agrees
        # (term 0); otherwise it can win on distant terms while q's data contradicts it.
        keep = (hk == q) | ok[h, bd, 0]
        h, hk, val, j0, bd = h[keep], hk[keep], val[keep], j0[keep], bd[keep]
        # F12b: a transported hypothesis localises q only within TOL_M (snaps to a neighbour 10 m
        # away). When q's own registration to j0 passes the term-0 check, take q's location from
        # that registration instead. k = q keeps F11's anchor location (pool=0 is F11 exactly).
        reg = (hk != q) & ok[h, bd, 0]
        if reg.any():
            jr = j0[reg]
            cj, sj = np.cos(pd[jr]), np.sin(pd[jr])
            l0 = cj * shift[q, jr, 0] - sj * shift[q, jr, 1] + td[jr, 0]
            l1 = sj * shift[q, jr, 0] + cj * shift[q, jr, 1] + td[jr, 1]
            j0 = j0.copy()
            d2r = (l0[:, None] - td[:, 0]) ** 2 + (l1[:, None] - td[:, 1]) ** 2
            if local:  # F15: stay on the trajectory near jr
                d2r = np.where(np.abs(jidx[None] - jr[:, None]) > LOCAL_PAD, np.inf, d2r)
            j0[reg] = np.argmin(d2r, 1)
        np.maximum.at(out[q], j0, val)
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
    ap.add_argument("--pool", type=int, default=None, help="F12: pool anchors of queries within N")
    ap.add_argument("--wide", action="store_true", help="F14: wide anchors (f10_refine --wide)")
    ap.add_argument("--local", action="store_true", help="F15: trajectory-local association")
    ap.add_argument("--tol-deg", type=float, default=None, help="override TOL_DEG for prediction gating")
    ap.add_argument("--tolerance-m", type=float, default=None, help="override TOL_M for prediction gating")
    ap.add_argument("--tol-m", type=float, default=TOL_M, help="F8 position tolerance (calibrated)")
    a = ap.parse_args()
    g = globals()
    if a.tol_deg is not None: g["TOL_DEG"] = a.tol_deg
    if a.tolerance_m is not None: g["TOL_M"] = a.tolerance_m
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src, reg = root / a.variant, root / f"{a.variant}_reg"
    dst = root / (
        f"{a.variant}_f15"
        if a.pool is not None and a.local
        else f"{a.variant}_f14"
        if a.pool is not None and a.wide
        else f"{a.variant}_f12"
        if a.pool is not None
        else f"{a.variant}_f8"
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
        if a.pool is not None:  # F12 implies F9 + F10 + F11
            anc = dict(np.load(reg / f"{'refpose_wide' if a.wide else 'refpose'}_{qn}__{dn}.npz"))
            f2 = f12_scores(*args, pool=a.pool, w=a.w, step=a.step, anchor=anc, local=a.local)
        elif a.chain:
            f2 = f8_scores(*args, tol_m=a.tol_m, w=a.w, step=a.step)
        else:
            anc = dict(np.load(reg / f"refpose_{qn}__{dn}.npz")) if a.refined else None
            f2 = f2_scores(
                *args, w=a.w, step=a.step, symmetric=a.symmetric, anchor=anc, delta=a.delta
            )
        np.savez_compressed(
            dst / f"dist_{qn}__{dn}.npz",
            **{("REG_F15" if a.pool is not None and a.local else "REG_F14" if a.pool is not None and a.wide else "REG_F12" if a.pool is not None else "REG_F8" if a.chain else "REG_F11" if a.delta else "REG_F10" if a.refined else "REG_F9" if a.symmetric else "REG_F6" if a.step > 1 else "REG_F5" if a.calibrated else "REG_F2"): 1.0 - f2},
        )
        print(json.dumps({"variant": dst.name, "pair": pr}), flush=True)


if __name__ == "__main__":
    main()
