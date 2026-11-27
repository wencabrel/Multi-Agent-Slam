"""F16 (no ground truth): localise each query by the consensus of its neighbours' registrations.

Finding on F15 misses (refined RIO odometry): 94 of 136 misses are one keyframe off (median 13-18 m),
in contiguous runs along featureless straight stretches. There the BEV registration slides along the
road, so q's own registration to its F15 pick misplaces q by ~16-19 m and the F15 snap lands on the
neighbouring keyframe. Local odometry is far more accurate than that slide. Each query k in
[q - P, q + P] gives a location of q in the database odometry frame: k's own registration to its F15
pick, carried to q by q's odometry. The median of those locations is snapped to the nearest database
keyframe within SNAP keyframes of q's F15 pick. Only the location changes; the F15 pick fixes the place.

--crop R: for registrations whose heading says same direction (|rot| < 90 deg), take the shift from
f1b_register --pose-crop R (regpose_crop<R>): the far ends of a +-100 m submap carry its odometry
drift and pull the same-direction peak ~12 m off. Opposite-direction shifts stay full-map (the crop
did not help them: R->D 0.905 -> 0.908, NTU worse with it everywhere).

usage: python -I .../f16_consensus.py --repo . --variant az30_rio_win150c100 --crop 25 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

P_DEFAULT, SNAP = 10, 30  # neighbour half-window, snap search half-window (keyframes)


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def consensus_pick(top, rot_deg, shift, oq, od, p=P_DEFAULT):
    """top [Nq] F15 picks; rot_deg [Nq, Nd]; shift [Nq, Nd, 2] (m, q in j's frame) -> picks [Nq]."""
    nq, k = len(top), np.arange(len(top))
    loc = od["xy"][top] + np.einsum("nij,nj->ni", np.stack([rot(a) for a in od["yaw"][top]]), shift[k, top])
    head = od["yaw"][top] + np.radians(rot_deg[k, top])
    out = np.empty(nq, int)
    for q in range(nq):
        ks = np.arange(max(0, q - p), min(nq, q + p + 1))
        d = oq["xy"][q] - oq["xy"][ks]
        c, s = np.cos(oq["yaw"][ks]), np.sin(oq["yaw"][ks])
        y = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)  # q in k's frame
        ch, sh = np.cos(head[ks]), np.sin(head[ks])
        cand = loc[ks] + np.stack([ch * y[:, 0] - sh * y[:, 1], sh * y[:, 0] + ch * y[:, 1]], 1)
        lo, hi = max(0, top[q] - SNAP), min(len(od["xy"]), top[q] + SNAP + 1)
        out[q] = lo + np.linalg.norm(od["xy"][lo:hi] - np.median(cand, 0), axis=1).argmin()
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
    dst = root / f"{a.variant}_f16"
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
        if a.crop:
            cp = np.load(reg / f"regpose_crop{a.crop}_{qn}__{dn}.npz")
            assert np.array_equal(cp["rot_deg"], rp["rot_deg"])
            same = np.abs((rp["rot_deg"] + 180.0) % 360.0 - 180.0) < 90.0
            shift = np.where(same[..., None], cp["shift_cells"].astype(float), shift)
        pick = consensus_pick(d15.argmin(1), rp["rot_deg"], shift, oq, od, a.p)
        dist = np.ones_like(d15)
        dist[np.arange(len(pick)), pick] = 0.0
        np.savez_compressed(dst / f"dist_{qn}__{dn}.npz", REG_F16=dist)
        print(json.dumps({"variant": dst.name, "pair": pr}), flush=True)


if __name__ == "__main__":
    main()
