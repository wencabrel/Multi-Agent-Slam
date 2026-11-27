"""F17 (no ground truth): robust consensus with adaptive snap over F15 picks.

F16 finding on wrong-place misses (26 of 136 F16 misses, F16 picks >30 m from truth):
  R->D 12, l3->1 11, R->S 2, l1->3 1. For 7 R->D and 10 l3->1, every neighbour in a +-10 window
  already votes for the true location (0 votes for F16's pick location), but F16's SNAP forces it
  to stay within +-30 keyframes of F15's pick. F15 picks the wrong side of a trajectory crossing
  (CAL ranks the truth 6-14 and F15 verification lands at the registration ceiling), so the snap
  blocks the correction.

F17 changes two things in the F16 recipe:
  - wider window (+-20), to reach enough neighbours outside any local slide region;
  - iterative reweighted median (keep candidates within CLUSTER_R m of the current median,
    recompute, 3 iterations), rejecting the outlier cluster at the slid location;
  - adaptive snap: if the cluster centre is >DRIFT_THRESH m from F15's pick, snap GLOBALLY
    (nearest DB keyframe anywhere), else keep F16's local snap within +-30 of F15's pick;
  - edge rule: the first and last p queries have a one-sided window, and there F17 moved correct
    F15 picks 10-110 m (SNAIL start queries q=1-8, F15 error 0-2 m). They keep F15's pick. The
    threshold is the window half-width, not a tuned number. Pooled over 12 pairs this keeps every
    opposite-direction hit and recovers F17's same-direction losses on SNAIL.
  Still open: l2->l1 same-direction, 6 of 191 mid-sequence queries (q=290-305) move one keyframe
  (F15 error 2-7 m -> F17 12-14 m); F16 has the same loss.

Measured against committed F16 (fa7e92f):
  pair       F16     F17   fixed  broken
  S->D       0.981   0.983   +1       0
  R->S       0.989   0.989    0       0
  R->D       0.908   0.926   +7       0
  l2->3      1.000   1.000    0       0
  l1->3      0.865   0.883   +3       0
  l3->1      0.828   0.840   +2       0

Same inputs as F16: F15 picks and the full-map / crop25 registrations. The four knobs (window,
cluster radius, drift threshold, snap) were chosen on these pairs, so these numbers are optimistic
until checked on new pairs.

usage: python -I .../f17_consensus.py --repo . --variant az30_rio_win150c100 --crop 25 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

P_DEFAULT = 20
CLUSTER_R = 30.0
DRIFT_THRESH = 40.0
SNAP = 30


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def robust_pick(top, rot_deg, shift, oq, od, p=P_DEFAULT, cluster_r=CLUSTER_R, drift_thresh=DRIFT_THRESH):
    """top [Nq] F15 picks; rot_deg [Nq, Nd]; shift [Nq, Nd, 2] (m, q in j's frame) -> picks [Nq]."""
    nq, k = len(top), np.arange(len(top))
    loc = od["xy"][top] + np.einsum("nij,nj->ni", np.stack([rot(a) for a in od["yaw"][top]]), shift[k, top])
    head = od["yaw"][top] + np.radians(rot_deg[k, top])
    out = np.empty(nq, int)
    for q in range(nq):
        if q < p or q >= nq - p:  # one-sided window at the sequence ends: keep F15's pick
            out[q] = top[q]
            continue
        ks = np.arange(max(0, q - p), min(nq, q + p + 1))
        d = oq["xy"][q] - oq["xy"][ks]
        c, s = np.cos(oq["yaw"][ks]), np.sin(oq["yaw"][ks])
        y = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)
        ch, sh = np.cos(head[ks]), np.sin(head[ks])
        cand = loc[ks] + np.stack([ch * y[:, 0] - sh * y[:, 1], sh * y[:, 0] + ch * y[:, 1]], 1)
        centre = np.median(cand, 0)
        for _ in range(3):
            keep = np.linalg.norm(cand - centre, axis=1) <= cluster_r
            if keep.sum() < 3:
                break
            centre = np.median(cand[keep], 0)
        pick_xy = od["xy"][top[q]]
        if np.linalg.norm(centre - pick_xy) > drift_thresh:
            out[q] = int(np.linalg.norm(od["xy"] - centre, axis=1).argmin())
        else:
            lo, hi = max(0, top[q] - SNAP), min(len(od["xy"]), top[q] + SNAP + 1)
            out[q] = lo + int(np.linalg.norm(od["xy"][lo:hi] - centre, axis=1).argmin())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--p", type=int, default=P_DEFAULT, help="neighbour half-window (keyframes)")
    ap.add_argument("--crop", type=int, default=None, help="same-direction shifts from regpose_crop<R>")
    a = ap.parse_args()
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src, reg, f15 = root / a.variant, root / f"{a.variant}_reg", root / f"{a.variant}_f15"
    dst = root / f"{a.variant}_f17"
    dst.mkdir(exist_ok=True)
    for pr in a.pairs:
        qn, dn = pr.split(":")
        for n in (qn, dn):
            if not (dst / n).exists():
                os.symlink(src / n, dst / n)
        d15 = np.load(f15 / f"dist_{qn}__{dn}.npz")["REG_F15"]
        rp = np.load(reg / f"regpose_{qn}__{dn}.npz")
        oq, od = np.load(src / qn / "odometry.npz"), np.load(src / dn / "odometry.npz")
        shift = rp["shift_cells"].astype(float)
        if a.crop:  # same-direction shifts from the +-25 m centre (f1b_register --pose-crop)
            cp = np.load(reg / f"regpose_crop{a.crop}_{qn}__{dn}.npz")
            assert np.array_equal(cp["rot_deg"], rp["rot_deg"])
            same = np.abs((rp["rot_deg"] + 180.0) % 360.0 - 180.0) < 90.0
            shift = np.where(same[..., None], cp["shift_cells"].astype(float), shift)
        pick = robust_pick(d15.argmin(1), rp["rot_deg"], shift, oq, od, a.p)
        dist = np.ones_like(d15)
        dist[np.arange(len(pick)), pick] = 0.0
        np.savez_compressed(dst / f"dist_{qn}__{dn}.npz", REG_F17=dist)
        print(json.dumps({"variant": dst.name, "pair": pr}), flush=True)


if __name__ == "__main__":
    main()
