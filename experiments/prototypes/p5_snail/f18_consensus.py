"""F18 (no ground truth): F17's consensus taken within one database pass.

Finding (l2->l1, the 6 queries F16/F17 lose against F15, q=290-305): the database trajectory l1
visits the same road twice (keyframe 109 and 630 are one place), and its own odometry frame
disagrees by about 11.5 m between the two passes. F17 pools neighbour votes from both passes,
takes one median, then snaps it against every database keyframe, so the snap lands one keyframe
off (F15 error 2.5 m -> F17 12 m). F15 states the rule that odometry is valid only locally along a
trajectory; F17 broke it.

F18 groups the votes by the F15 locality rule (votes k and j are the same pass when
|top[k] - top[j]| <= LOCAL_SLOPE * |k - j| + LOCAL_PAD, F15's constants), takes the largest group,
computes F17's robust median inside it, and snaps only to keyframes within SNAP of that group's
own anchors. No new constant.

usage: python -I .../f18_consensus.py --repo . --variant az30_rio_win150c100 --crop 25 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("f17", HERE / "f17_consensus.py")
f17 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(f17)
LOCAL_SLOPE, LOCAL_PAD = 1.5, 5  # F15's trajectory-locality rule (f2_verify.py)


def same_pass_groups(ks: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Component label per vote; votes linked when F15's locality rule holds between their anchors."""
    gap = np.abs(ks[:, None] - ks[None, :])
    near = np.abs(top[ks][:, None] - top[ks][None, :]) <= LOCAL_SLOPE * gap + LOCAL_PAD
    return connected_components(csr_matrix(near), directed=False)[1]


def grouped_pick(top, rot_deg, shift, oq, od, p=f17.P_DEFAULT, cluster_r=f17.CLUSTER_R, snap=f17.SNAP):
    nq, k = len(top), np.arange(len(top))
    rot = f17.rot
    loc = od["xy"][top] + np.einsum("nij,nj->ni", np.stack([rot(a) for a in od["yaw"][top]]), shift[k, top])
    head = od["yaw"][top] + np.radians(rot_deg[k, top])
    out = np.empty(nq, int)
    for q in range(nq):
        if q < p or q >= nq - p:
            out[q] = top[q]
            continue
        ks = np.arange(max(0, q - p), min(nq, q + p + 1))
        lab = same_pass_groups(ks, top)
        keep_g = np.bincount(lab).argmax()  # largest group; ties -> lowest label (earliest vote)
        ks = ks[lab == keep_g]
        d = oq["xy"][q] - oq["xy"][ks]
        c, s = np.cos(oq["yaw"][ks]), np.sin(oq["yaw"][ks])
        y = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)
        ch, sh = np.cos(head[ks]), np.sin(head[ks])
        cand = loc[ks] + np.stack([ch * y[:, 0] - sh * y[:, 1], sh * y[:, 0] + ch * y[:, 1]], 1)
        centre = np.median(cand, 0)
        for _ in range(3):
            kp = np.linalg.norm(cand - centre, axis=1) <= cluster_r
            if kp.sum() < 3:
                break
            centre = np.median(cand[kp], 0)
        allowed = np.zeros(len(od["xy"]), bool)
        for a in np.unique(top[ks]):
            allowed[max(0, a - snap) : a + snap + 1] = True
        j = np.flatnonzero(allowed)
        out[q] = j[np.linalg.norm(od["xy"][j] - centre, axis=1).argmin()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--p", type=int, default=f17.P_DEFAULT)
    ap.add_argument("--crop", type=int, default=None)
    a = ap.parse_args()
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src, reg, f15 = root / a.variant, root / f"{a.variant}_reg", root / f"{a.variant}_f15"
    dst = root / f"{a.variant}_f18"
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
        pick = grouped_pick(d15.argmin(1), rp["rot_deg"], shift, oq, od, a.p)
        dist = np.ones_like(d15)
        dist[np.arange(len(pick)), pick] = 0.0
        np.savez_compressed(dst / f"dist_{qn}__{dn}.npz", REG_F18=dist)
        print(json.dumps({"variant": dst.name, "pair": pr}), flush=True)


if __name__ == "__main__":
    main()
