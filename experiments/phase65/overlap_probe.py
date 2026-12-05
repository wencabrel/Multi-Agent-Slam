"""Phase 6.5: do a night session and the day session of the same place overlap?  Measured with the REFERENCE sensor only (LiDAR submaps in the reference worlds; scoring side, never an input of the method).

For several windows of the night session, the LiDAR submap (reference poses) is registered into the whole day LiDAR map: FPFH features + RANSAC, then ICP.  fitness = share of the window's points within `thr` of the day map
after registration; > 0.5 with a small RMSE = the window lies in the day map.  Also returns the relative transform (night world -> day world) used later to express both sessions in one frame FOR SCORING.

usage: PYTHONPATH=. python experiments/phase65/overlap_probe.py --repo . --day canteen --night canteen_night
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

o3d.utility.random.seed(0)                                    # the feature-matching RANSAC is random; seeded so that every run draws the same samples

VOX = 0.6


def submap(repo: Path, seq: str, lo: int, hi: int, step: int = 1):
    z = np.load(repo / f"data/super4dr_bag/{seq}/lidar_imu.npz")
    ref = np.load(repo / f"outputs/phase65/ref_{seq}.npz")["T"]
    pts, off = z["lid_pts"], z["lid_off"]
    P = []
    for f in range(lo, min(hi, len(ref)), step):
        X = pts[off[f] : off[f + 1]].astype(np.float64)
        P.append(X @ ref[f, :3, :3].T + ref[f, :3, 3])
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(np.concatenate(P))
    return p.voxel_down_sample(VOX)


def features(p):
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOX * 3, max_nn=30))
    return o3d.pipelines.registration.compute_fpfh_feature(p, o3d.geometry.KDTreeSearchParamHybrid(radius=VOX * 8, max_nn=100))


def register(src, dst, f_src, f_dst, thr=1.0, iters=200000):
    r = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src, dst, f_src, f_dst, True, VOX * 2.5, o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9), o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(VOX * 2.5)],
        o3d.pipelines.registration.RANSACConvergenceCriteria(iters, 0.999))
    r2 = o3d.pipelines.registration.registration_icp(src, dst, thr, r.transformation, o3d.pipelines.registration.TransformationEstimationPointToPlane())
    return r2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--day", required=True)
    ap.add_argument("--night", required=True)
    ap.add_argument("--win", type=int, default=60, help="scans per night window (5 Hz)")
    a = ap.parse_args()
    nd = len(np.load(a.repo / f"outputs/phase65/ref_{a.night}.npz")["T"])
    dd = len(np.load(a.repo / f"outputs/phase65/ref_{a.day}.npz")["T"])
    day = submap(a.repo, a.day, 0, dd, 2)
    day.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOX * 3, max_nn=30))
    f_day = features(day)
    print(f"{a.day}: day map {len(day.points)} points", flush=True)
    res = []
    for lo in np.linspace(0, nd - a.win, 5).astype(int):
        w = submap(a.repo, a.night, lo, lo + a.win)
        f = features(w)
        r = register(w, day, f, f_day)
        print(f"{a.night} scans {lo}-{lo + a.win}: fitness {r.fitness:.2f}  inlier RMSE {r.inlier_rmse:.2f} m", flush=True)
        res.append((lo, r.fitness, r.inlier_rmse, r.transformation))
    np.save(a.repo / f"outputs/phase65/overlap_{a.night}.npy", np.array([(lo, fit, rmse) for lo, fit, rmse, _ in res]))
    best = max(res, key=lambda x: x[1])
    np.save(a.repo / f"outputs/phase65/T_day_night_{a.night}.npy", best[3])
    print(f"best window {best[0]}: fitness {best[1]:.2f}")


if __name__ == "__main__":
    main()
