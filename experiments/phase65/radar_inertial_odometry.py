"""Phase 6.5: radar-inertial odometry of the Super4DR sequences (the method: radar + IMU only, no LiDAR).

  * ego-velocity of every radar frame from the Doppler (robust LSQ, `scan_lsq` of the Phase 5 prototype), canonical frame (x forward, y left, z up);
  * attitude: the IMU's own gravity-aligned orientation R_wi(t) (AHRS) composed with the IMU -> radar rotation R_ic = Rz(-90 deg) (fitted on four sequences, experiments/phase65/calibrate_imu.py: yaw -87.5 ..
    -94.3 deg, tilt < 1.5 deg except one fit);  --attitude gyro integrates the raw gyro instead (Phase 2 vehicle logic);
  * position: trapezoidal integration of the world-frame velocity.

usage: PYTHONPATH=. python experiments/phase65/radar_inertial_odometry.py --repo . --seq canteen canteen_night library library_night [--attitude ahrs|gyro]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

HERE = Path(__file__).resolve().parent
_p = importlib.util.spec_from_file_location("p5odo", HERE.parent / "prototypes/p5_snail/radar_odometry.py")
p5odo = importlib.util.module_from_spec(_p)
_p.loader.exec_module(p5odo)
_e = importlib.util.spec_from_file_location("traj_eval", HERE.parent / "front_end/traj_eval.py")
traj_eval = importlib.util.module_from_spec(_e)
_e.loader.exec_module(traj_eval)

R_IC = Rot.from_euler("z", -90.0, degrees=True).as_matrix()          # IMU -> radar (canonical), see calibrate_imu.py


def ego_velocities(radar) -> np.ndarray:
    xyz, vel, off = radar["xyz"], radar["velocity"], radar["offsets"]
    v = np.full((len(off) - 1, 3), np.nan)
    for f in range(len(off) - 1):
        s = slice(off[f], off[f + 1])
        r = p5odo.scan_lsq(xyz[s].astype(float), vel[s].astype(float))
        if r is not None and r[0] is not None:
            v[f] = r[0]
    for k in range(len(v)):                                            # holes: previous velocity
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else 0.0
    return v


def attitude(imu, t_scan, kind: str) -> np.ndarray:
    ti = imu["imu_t"]
    if kind == "ahrs":
        Rwi = Slerp(ti, Rot.from_quat(imu["imu_q"]))(np.clip(t_scan, ti[0], ti[-1])).as_matrix()
        return Rwi @ R_IC
    # gyro: integrate the raw gyro (exponential map), gravity-aligned start from the AHRS tilt, bias = mean over the first 2 s
    g = imu["imu_gyro"] - imu["imu_gyro"][: int(2 / np.median(np.diff(ti)))].mean(0)
    R = Rot.from_quat(imu["imu_q"][0]).as_matrix()
    Rs = np.empty((len(ti), 3, 3))
    Rs[0] = R
    for k in range(1, len(ti)):
        R = R @ Rot.from_rotvec(g[k - 1] * (ti[k] - ti[k - 1])).as_matrix()
        Rs[k] = R
    idx = np.clip(np.searchsorted(ti, t_scan), 0, len(ti) - 1)
    return Rs[idx] @ R_IC


def integrate(R, v, t) -> np.ndarray:
    vw = np.einsum("nij,nj->ni", R, v)
    p = np.zeros((len(t), 3))
    dt = np.diff(t)
    for k in range(1, len(t)):
        p[k] = p[k - 1] + 0.5 * (vw[k - 1] + vw[k]) * dt[k - 1]
    return p


def reference_at(repo: Path, seq: str, t_query: np.ndarray) -> np.ndarray:
    ref = np.load(repo / f"outputs/phase65/ref_{seq}.npz")
    Rc = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T = ref["T"].copy()
    T[:, :3, :3] = T[:, :3, :3] @ Rc.T
    q = Rot.from_matrix(T[:, :3, :3])
    t = ref["t"]
    ok = (t_query >= t[0]) & (t_query <= t[-1])
    out = np.tile(np.eye(4), (len(t_query), 1, 1))
    sl = Slerp(t, q)(t_query[ok])
    out[ok, :3, :3] = sl.as_matrix()
    out[ok, :3, 3] = np.stack([np.interp(t_query[ok], t, T[:, :3, 3][:, k]) for k in range(3)], 1)
    out[~ok] = np.nan                                                   # outside the reference's time span
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--attitude", choices=("ahrs", "gyro"), default="ahrs")
    ap.add_argument("--out", type=Path, default=Path("outputs/phase65"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.seq:
        radar = np.load(a.repo / f"data/super4dr_bag/{s}/radar.npz")
        imu = np.load(a.repo / f"data/super4dr_bag/{s}/lidar_imu.npz")
        t = radar["stamp"]
        v = ego_velocities(radar)
        R = attitude(imu, t, a.attitude)
        p = integrate(R, v, t)
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = R, p
        np.savez(a.out / f"rio_{s}_{a.attitude}.npz", t=t, T=T, v=v)
        m = traj_eval.evaluate(T, reference_at(a.repo, s, t))
        print(json.dumps({"seq": s, "attitude": a.attitude, "frames": m["frames"], "path_m": m["path_m"], "ate_m": m["ate_m"], "rpe100_m": m["rpe_m"], "rpe100_deg": m["rpe_deg"]}), flush=True)


if __name__ == "__main__":
    main()
