"""Phase 6: per-keyframe point windows for the SNAIL sessions (second dataset, run unchanged from the NTU pipeline).

SNAIL caches (outputs/p5_snail/cache/snail_<R|S|D>_oculii_ro.npz) hold the Doppler-selected static points of every frame and the real radar-inertial odometry poses
(make_odom_cache.py); the reference (gt_xy, gt_heading; UTM, shared by the sessions) is used for scoring only.  For every 10 m keyframe i the static points of the frames
of keyframes i-2 .. i+2 (|z| <= 3 m in the keyframe frame) are carried into keyframe i's frame with the odometry, ~24 random points per frame, shuffled and kept
(MAXP per keyframe; a budget M takes the first M, so budgets are nested) -- the same construction as build_point_sets.py for NTU.

usage: PYTHONPATH=. python experiments/phase6/snail_build.py --repo . --out <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MAXP, PER_FRAME = 512, 24
SESSIONS = ("R", "S", "D")


def proto_keyframes(p: np.ndarray, spacing: float = 10.0) -> np.ndarray:
    path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return np.unique(np.searchsorted(path, np.arange(0.0, path[-1] + 1e-9, spacing)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0, help="seed of the random point subsets (replicates)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for s in SESSIONS:
        z = np.load(a.repo / f"outputs/p5_snail/cache/snail_{s}_oculii_ro.npz", allow_pickle=True)
        pts, off, R, p, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
        kf = proto_keyframes(p)
        n, nF = len(kf), len(R)
        seg = np.r_[kf, nF]                                            # keyframe i covers frames seg[i] .. seg[i+1]-1
        out = np.zeros((n, MAXP, 3), np.float32)
        cnt = np.zeros(n, np.int32)
        # per-frame random subsample (world frame), computed once
        sub = []
        for f in range(nF):
            P = pts[off[f] : off[f + 1], :3]
            if len(P) > PER_FRAME:
                P = P[rng.choice(len(P), PER_FRAME, replace=False)]
            sub.append(P @ R[f].T + p[f])
        for i in range(n):
            lo, hi = seg[max(0, i - 2)], seg[min(n - 1, i + 2) + 1]
            W = np.concatenate(sub[lo:hi]) if hi > lo else np.zeros((0, 3))
            L = (W - p[kf[i]]) @ R[kf[i]]
            L = L[np.abs(L[:, 2]) <= 3.0]
            L = L[rng.permutation(len(L))][:MAXP]
            out[i, : len(L)] = L
            cnt[i] = len(L)
        np.savez(a.out / f"snail_{s}.npz", pts=out, cnt=cnt, R=R[kf], p=p[kf], t=t[kf], ref_xy=z["gt_xy"][kf], ref_yaw=z["gt_heading"][kf])
        print("saved", s, "keyframes", n, "median points per window", int(np.median(cnt)), flush=True)


if __name__ == "__main__":
    main()
