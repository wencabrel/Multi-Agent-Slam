"""Phase 6.5: REFERENCE trajectory of a Super4DR sequence by LiDAR scan matching (SCORING ONLY: the method never reads the LiDAR; the bags carry no reference poses).

Scan-to-local-map generalized ICP (open3d): every scan (5 Hz, `scripts/bag_lidar_imu_to_npz.py`) is registered to a voxel map of the last M keyframes, starting from a constant-velocity prediction.  No loop closure: the
reference drifts slowly, so scoring aligns each session rigidly to it and the closure error (end point back to the start where the route returns) is reported as the reference's own quality.

usage: PYTHONPATH=. python experiments/phase65/reference_lidar_odometry.py --repo . --seq canteen_night [--max-scans N]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import open3d as o3d

VOX, KEY_EVERY, M_KEYS, MAXC = 0.5, 3, 25, 1.5


def cloud(X: np.ndarray, voxel: float):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(X.astype(np.float64))
    p = p.voxel_down_sample(voxel)
    p.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(20))
    return p


def run(pts: np.ndarray, off: np.ndarray, max_scans: int | None = None, verbose: bool = True):
    n = len(off) - 1 if max_scans is None else min(max_scans, len(off) - 1)
    T = [np.eye(4)]
    keys: list = []
    cur_map = None
    vel = np.eye(4)
    t0 = time.time()
    for f in range(n):
        sc = cloud(pts[off[f] : off[f + 1]], VOX)
        if f == 0:
            keys.append((T[0], sc))
            cur_map = cloud(np.asarray(sc.points), VOX)
            continue
        init = T[-1] @ vel
        res = o3d.pipelines.registration.registration_generalized_icp(
            sc, cur_map, MAXC, init, o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(), o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
        Tn = res.transformation if res.fitness > 0.3 else init
        vel = np.linalg.inv(T[-1]) @ Tn
        T.append(Tn)
        if f % KEY_EVERY == 0:
            keys.append((Tn, sc))
            pm = o3d.geometry.PointCloud()
            for Tk, pc in keys[-M_KEYS:]:
                q = o3d.geometry.PointCloud(pc)
                q.transform(Tk)
                pm += q
            pm = pm.voxel_down_sample(VOX)
            pm.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(20))
            cur_map = pm
        if verbose and f % 200 == 0:
            print(f"scan {f}/{n}  {time.time() - t0:.0f} s", flush=True)
    return np.stack(T)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", required=True)
    ap.add_argument("--max-scans", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/phase65"))
    a = ap.parse_args()
    z = np.load(a.repo / f"data/super4dr_bag/{a.seq}/lidar_imu.npz")
    T = run(z["lid_pts"], z["lid_off"], a.max_scans)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / f"ref_{a.seq}.npz", T=T, t=z["lid_stamp"][: len(T)], bag_time=z["lid_bag_time"][: len(T)])
    p = T[:, :3, 3]
    path = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    print(f"{a.seq}: {len(T)} poses, path {path:.0f} m, start-to-end {np.linalg.norm(p[-1] - p[0]):.1f} m")


if __name__ == "__main__":
    main()
