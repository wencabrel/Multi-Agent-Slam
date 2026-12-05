"""Phase 7, review condition 2: a STANDARD radar-inertial EKF (Doppler ego-velocity + IMU, gyro and accelerometer bias states), the baseline the heading estimate has to be compared with.

Error-state EKF, 15 states  [d_theta, d_v, d_p, d_bg, d_ba]  (orientation error, world velocity, world position, gyro bias, accelerometer bias), the IMU frame is the body frame.
  nominal   R <- R exp((w - bg) dt),  v <- v + (R (a - ba) + g) dt,  p <- p + v dt + 0.5 (R (a - ba) + g) dt^2     (zero-order hold between IMU samples)
  Doppler   z = R_IC^T R^T v   (the radar's ego velocity in its own axes, the same velocities as radar_inertial_odometry.ego_velocities_prior), sigma 0.1 m/s per axis, chi-square gate (3 dof, 99.9 %)
  start     R0 = the IMU's own orientation at the first sample, v0 from the first Doppler velocity, gyro and accelerometer bias 0 (the platform never stands still, so there is no standstill to read a bias from:
          the mean of the first 2 s, tried first, was 1.7 and 3.1 deg/s on the two night runs against a true bias of about 0.1 deg/s, and gave 3-D ATE 3.5-82 m)
No map, no LiDAR, no reference.  Noise levels are fixed constants (below), not tuned per sequence.
Known property of this design (it is the design of x-RIO / EKF-RIO): gravity makes roll and pitch observable and the Doppler velocity makes the horizontal gyro biases observable, but a constant
rotation about the vertical changes neither the Doppler velocity in the sensor frame nor the gravity direction, so the YAW is unobservable (its standard deviation never shrinks).  The vertical gyro bias is only weakly observable (through the roll / pitch wobble): in simulation (tests/test_radar_inertial_ekf.py, 6 noise seeds, true bias 0.0017 rad/s) the final vertical bias error is zero-mean with a
standard deviation of 0.004 rad/s, larger than the bias itself, so the estimate is noise-driven; freezing the accelerometer bias does not change that.
Output rio_<seq>_ekf.npz (t, T radar pose, v) like the other odometry versions, plus the filter's own yaw standard deviation and gyro-z bias.

usage (repo root): PYTHONPATH=. python experiments/phase65/radar_inertial_ekf.py --seq canteen ...
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("rio", HERE / "radar_inertial_odometry.py")
rio = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rio)

GRAVITY = np.array([0.0, 0.0, -9.80665])
SIGMA_GYRO, SIGMA_ACC = 3e-3, 3e-2            # white noise density, rad/s/sqrt(Hz), m/s^2/sqrt(Hz)
SIGMA_BG, SIGMA_BA = 1e-5, 1e-3               # bias random walk, rad/s^2/sqrt(Hz), m/s^3/sqrt(Hz)
SIGMA_DOPPLER = 0.1                           # m/s per axis
GATE = 16.27                                  # chi-square 99.9 %, 3 dof
P0 = dict(theta=np.radians(1.0), yaw=np.radians(5.0), v=0.3, p=1e-3, bg=0.01, ba=0.1)


def skew(a: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


class RadarInertialEKF:
    def __init__(self, R0, v0, bg0, ba0=None):
        self.R, self.v, self.p = R0.copy(), v0.copy(), np.zeros(3)
        self.bg, self.ba = bg0.copy(), np.zeros(3) if ba0 is None else ba0.copy()
        d = np.r_[np.full(3, P0["theta"]), np.full(3, P0["v"]), np.full(3, P0["p"]), np.full(3, P0["bg"]), np.full(3, P0["ba"])]
        self.P = np.diag(d**2)
        Pw = np.diag([P0["theta"] ** 2, P0["theta"] ** 2, P0["yaw"] ** 2])       # orientation error in the gravity-aligned world: roll / pitch tight, yaw loose
        self.P[0:3, 0:3] = R0.T @ Pw @ R0                                         # the filter's error is in the body frame: d_theta_body = R^T d_theta_world
        self.rejected = 0
        self.updates = 0

    def propagate(self, w, a, dt):
        """one IMU step, measurements held over dt"""
        if dt <= 0:
            return
        wc, ac = w - self.bg, a - self.ba
        Ra = self.R @ ac
        F = np.eye(15)
        F[0:3, 0:3] = Rot.from_rotvec(-wc * dt).as_matrix()
        F[0:3, 9:12] = -np.eye(3) * dt
        F[3:6, 0:3] = -self.R @ skew(ac) * dt
        F[3:6, 12:15] = -self.R * dt
        F[6:9, 0:3] = -0.5 * self.R @ skew(ac) * dt**2
        F[6:9, 3:6] = np.eye(3) * dt
        Q = np.zeros((15, 15))
        Q[0:3, 0:3] = np.eye(3) * (SIGMA_GYRO**2 * dt)
        Q[3:6, 3:6] = np.eye(3) * (SIGMA_ACC**2 * dt)
        Q[9:12, 9:12] = np.eye(3) * (SIGMA_BG**2 * dt)
        Q[12:15, 12:15] = np.eye(3) * (SIGMA_BA**2 * dt)
        self.P = F @ self.P @ F.T + Q
        self.p = self.p + self.v * dt + 0.5 * (Ra + GRAVITY) * dt**2
        self.v = self.v + (Ra + GRAVITY) * dt
        self.R = self.R @ Rot.from_rotvec(wc * dt).as_matrix()

    def doppler(self, z, R_ic, sigma=SIGMA_DOPPLER):
        """update with the radar-frame ego velocity z (3,)"""
        vb = self.R.T @ self.v
        h = R_ic.T @ vb
        H = np.zeros((3, 15))
        H[:, 0:3] = R_ic.T @ skew(vb)
        H[:, 3:6] = R_ic.T @ self.R.T
        r = z - h
        S = H @ self.P @ H.T + np.eye(3) * sigma**2
        if float(r @ np.linalg.solve(S, r)) > GATE:
            self.rejected += 1
            return
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ r
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ (np.eye(3) * sigma**2) @ K.T          # Joseph form
        self.R = self.R @ Rot.from_rotvec(dx[0:3]).as_matrix()
        self.v, self.p = self.v + dx[3:6], self.p + dx[6:9]
        self.bg, self.ba = self.bg + dx[9:12], self.ba + dx[12:15]
        self.updates += 1

    def yaw_std(self):
        """standard deviation (rad) of the rotation about the world vertical: the body-frame error d_theta mapped to the world, vertical component"""
        w = self.R[2, :]                                   # world z row: (R d_theta)_z = R[2,:] . d_theta
        return float(np.sqrt(max(w @ self.P[0:3, 0:3] @ w, 0.0)))


def run(imu, t_radar, v_radar):
    ti, keep = np.unique(imu["imu_t"], return_index=True)             # the bag has duplicated stamps
    gyro, acc, q = imu["imu_gyro"][keep], imu["imu_acc"][keep], imu["imu_q"][keep]
    bg0 = np.zeros(3)
    R0 = Rot.from_quat(q[0]).as_matrix()
    f = RadarInertialEKF(R0, R0 @ rio.R_IC @ v_radar[0], bg0)
    out_R, out_p, out_v, out_yaw, out_bgz = [], [], [], [], []
    k = int(np.searchsorted(ti, t_radar[0]))                          # IMU sample index at the first radar frame: start the filter there
    f.R = Rot.from_quat(q[min(k, len(ti) - 1)]).as_matrix()
    f.v = f.R @ rio.R_IC @ v_radar[0]
    t_now = ti[min(k, len(ti) - 1)]
    for i, tr in enumerate(t_radar):
        while k < len(ti) and ti[k] <= tr:                            # IMU samples up to the radar stamp (measurement held until the next sample)
            f.propagate(0.5 * (gyro[k] + gyro[k - 1]), 0.5 * (acc[k] + acc[k - 1]), ti[k] - t_now) if k > 0 else None
            t_now = ti[k]
            k += 1
        if tr > t_now and k > 0:
            f.propagate(gyro[k - 1], acc[k - 1], tr - t_now)
            t_now = tr
        if np.isfinite(v_radar[i]).all():
            f.doppler(v_radar[i], rio.R_IC)
        out_R.append(f.R @ rio.R_IC)
        out_p.append(f.p.copy())
        out_v.append(f.v.copy())
        out_yaw.append(f.yaw_std())
        out_bgz.append(float(f.bg[2]))
    T = np.tile(np.eye(4), (len(t_radar), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = np.array(out_R), np.array(out_p)
    return T, np.array(out_yaw), np.array(out_bgz), f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/phase65"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.seq:
        radar = np.load(a.repo / f"data/super4dr_bag/{s}/radar.npz")
        imu = np.load(a.repo / f"data/super4dr_bag/{s}/lidar_imu.npz")
        t = radar["stamp"]
        v = rio.ego_velocities_prior(radar)
        T, yaw_std, bgz, f = run(imu, t, v)
        tag = "ekf"
        np.savez(a.out / f"rio_{s}_{tag}.npz", t=t, T=T, v=v, yaw_std=yaw_std, bgz=bgz)
        m = rio.traj_eval.evaluate(T, rio.reference_at(a.repo, s, t))
        print(json.dumps({"seq": s, "attitude": tag, "frames": m["frames"], "path_m": m["path_m"], "ate_m": m["ate_m"], "rpe100_m": m["rpe_m"], "rpe100_deg": m["rpe_deg"],
                          "yaw_std_deg_start": round(float(np.degrees(yaw_std[0])), 2), "yaw_std_deg_end": round(float(np.degrees(yaw_std[-1])), 2),
                          "gyro_z_bias_deg_s_start": round(float(np.degrees(bgz[0])), 4), "gyro_z_bias_deg_s_end": round(float(np.degrees(bgz[-1])), 4),
                          "doppler_updates": f.updates, "doppler_rejected": f.rejected}), flush=True)


if __name__ == "__main__":
    main()
