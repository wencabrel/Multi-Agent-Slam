"""Phase 6.5: the night session's REFERENCE expressed in the day session's reference world, piecewise (SCORING SIDE ONLY; the method never reads the LiDAR).

Both LiDAR references are odometry (no loop closure), so each has its own slow drift and a single rigid transform between the two worlds is only locally valid.  The coarse probe (overlap_probe.py: feature matching
+ RANSAC on 60-scan windows) gives a good transform for the best window; every other window of the night session is then registered into the day map by coarse-to-fine point-to-plane ICP SEEDED with the transform of
the nearest already-registered window, chaining outward from the best one (feature matching on short windows lacks structure and runs to its iteration limit: measured 100+ s per window and fitness 0.2-0.5).  A
window is accepted at fitness >= MIN_FIT; a scan takes the transform of the nearest accepted window (killer_demo.night_to_day_per_scan).

usage: PYTHONPATH=. python experiments/phase65/register_night_to_day.py --repo . --day canteen --night canteen_night
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("overlap_probe", HERE / "overlap_probe.py")
op = importlib.util.module_from_spec(_s)
_s.loader.exec_module(op)
MIN_FIT = 0.9


def icp(src, dst, init):
    T = init
    r = None
    for thr, it in ((4.0, 30), (1.5, 30), (0.75, 40)):
        r = o3d.pipelines.registration.registration_icp(src, dst, thr, T, o3d.pipelines.registration.TransformationEstimationPointToPlane(), o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=it))
        T = r.transformation
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--day", required=True)
    ap.add_argument("--night", required=True)
    ap.add_argument("--win", type=int, default=60)
    ap.add_argument("--stride", type=int, default=20)
    a = ap.parse_args()
    out = a.repo / "outputs/phase65"
    nd = len(np.load(out / f"ref_{a.night}.npz")["T"])
    dd = len(np.load(out / f"ref_{a.day}.npz")["T"])
    day = op.submap(a.repo, a.day, 0, dd, 2)
    day.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=op.VOX * 3, max_nn=30))
    T_best = np.load(out / f"T_day_night_{a.night}.npy")
    prob = np.load(out / f"overlap_{a.night}.npy")                         # (window start, fitness, rmse) of the coarse probe
    lo_best = int(prob[np.argmax(prob[:, 1]), 0])
    starts = list(range(0, nd - a.win + 1, a.stride))
    centre = {lo: lo + a.win // 2 for lo in starts}
    seed_lo = min(starts, key=lambda lo: abs(lo - lo_best))
    done = {}
    order = sorted(starts, key=lambda lo: abs(lo - seed_lo))
    for lo in order:
        w = op.submap(a.repo, a.night, lo, lo + a.win)
        w.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=op.VOX * 3, max_nn=30))
        ok = [k for k, v in done.items() if v[0] >= MIN_FIT]
        init = T_best if not ok else done[min(ok, key=lambda k: abs(k - lo))][1]
        r = icp(w, day, init)
        done[lo] = (r.fitness, r.transformation, r.inlier_rmse)
        print(f"{a.night} scans {lo}-{lo + a.win}: fitness {r.fitness:.2f} rmse {r.inlier_rmse:.2f}", flush=True)
    ss = sorted(done)
    np.savez(out / f"night_to_day_{a.night}.npz", win=np.array([(lo, lo + a.win, done[lo][0], done[lo][2]) for lo in ss]), T=np.stack([done[lo][1] for lo in ss]))
    acc = [lo for lo in ss if done[lo][0] >= MIN_FIT]
    print(f"{a.night}: {len(acc)} of {len(ss)} windows accepted (fitness >= {MIN_FIT}), scans {min(acc) if acc else None}-{max(acc) + a.win if acc else None}")


if __name__ == "__main__":
    main()
