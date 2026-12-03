"""Phase 6.5: IMU -> radar extrinsic of the Super4DR rig from data (the bags carry none).

The IMU publishes its own orientation R_wi(t) (gravity-aligned AHRS).  The LiDAR reference gives the orientation of the radar / `car` frame R_ref(t) in the LiDAR world.  They satisfy R_ref(t) = K R_wi(t) R_ic with a constant world
rotation K (the AHRS world vs the LiDAR world) and the constant sensor rotation R_ic (IMU -> radar, canonical frame).  Both are fitted by robust least squares on the rotation residual; what the odometry needs is the
PRODUCT K R_wi(t) R_ic = the radar orientation, which is determined even where K and R_ic separately are not (rotation about the vertical only).  The reference is used for this CALIBRATION only; the same
(K-free) R_ic is then applied to every sequence and its consistency across sequences is reported.

usage: PYTHONPATH=. python experiments/phase65/calibrate_imu.py --repo . --seq canteen canteen_night library library_night
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from core.pipeline.datasets.super4dr import R_CANONICAL_FROM_CAR


def load(repo: Path, seq: str):
    z = np.load(repo / f"data/super4dr_bag/{seq}/lidar_imu.npz")
    ref = np.load(repo / f"outputs/phase65/ref_{seq}.npz")
    Rc = np.asarray(R_CANONICAL_FROM_CAR, float)
    R_ref = np.einsum("nij,kj->nik", ref["T"][:, :3, :3], Rc)                 # world <- canonical radar frame:  T_w,car R^T
    q = z["imu_q"]
    R_wi = Rot.from_quat(q)
    t_i, t_l = z["imu_t"], z["lid_stamp"][: len(R_ref)]
    ok = (t_l >= t_i[0]) & (t_l <= t_i[-1])
    Rwi_l = Slerp(t_i, R_wi)(t_l[ok])
    return R_ref[ok], Rwi_l.as_matrix(), t_l[ok]


def fit(R_ref, R_wi, sub=3):
    R_ref, R_wi = R_ref[::sub], R_wi[::sub]

    def res(p):
        K, Ric = Rot.from_rotvec(p[:3]).as_matrix(), Rot.from_rotvec(p[3:]).as_matrix()
        pred = np.einsum("ij,njk,kl->nil", K, R_wi, Ric)
        return Rot.from_matrix(np.einsum("nji,njk->nik", R_ref, pred)).as_rotvec().ravel()

    best = None
    for yaw in np.radians([0, 90, 180, 270]):                                  # the AHRS heading is arbitrary: try the four quadrants for K
        p0 = np.r_[0, 0, yaw, 0, 0, 0]
        s = least_squares(res, p0, loss="soft_l1", f_scale=0.05)
        if best is None or s.cost < best.cost:
            best = s
    r = res(best.x).reshape(-1, 3)
    return Rot.from_rotvec(best.x[:3]).as_matrix(), Rot.from_rotvec(best.x[3:]).as_matrix(), np.degrees(np.linalg.norm(r, axis=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", nargs="+", required=True)
    a = ap.parse_args()
    out = {}
    for s in a.seq:
        R_ref, R_wi, t = load(a.repo, s)
        K, Ric, err = fit(R_ref, R_wi)
        out[s] = (K, Ric)
        print(f"{s:14s} {len(t)} orientations | residual median {np.median(err):.2f} deg, p90 {np.percentile(err, 90):.2f} deg | R_ic rotvec(deg) {np.round(np.degrees(Rot.from_matrix(Ric).as_rotvec()), 2)}", flush=True)
    ks = list(out)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            d = np.degrees(np.linalg.norm(Rot.from_matrix(out[ks[i]][1].T @ out[ks[j]][1]).as_rotvec()))
            print(f"   angle between the R_ic of {ks[i]} and {ks[j]}: {d:.2f} deg")


if __name__ == "__main__":
    main()
