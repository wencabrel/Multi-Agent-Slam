"""Phase 6.5: radar-inertial odometry of the Super4DR sequences (the method: radar + IMU only, no LiDAR).

  * ego-velocity of every radar frame from the Doppler (robust LSQ, `scan_lsq` of the Phase 5 prototype), canonical frame (x forward, y left, z up);
  * attitude: the IMU's own gravity-aligned orientation R_wi(t) (AHRS) composed with the IMU -> radar rotation R_ic = Rz(-90 deg) (fitted on four sequences, experiments/phase65/calibrate_imu.py: yaw -87.5 ..
    -94.3 deg, tilt < 1.5 deg except one fit);  --attitude gyro integrates the raw gyro instead (Phase 2 vehicle logic);
  * position: trapezoidal integration of the world-frame velocity.
  * --attitude gyrobias (the heading fix): measured on the four sequences (2026-12-04), the AHRS heading wanders by 5.4 deg rms (-16 .. +11 deg) from the true heading while the raw gyro z has a nearly constant
    bias of 0.09-0.12 deg/s (heading error 0.6-1.3 deg rms once it is removed); the platform never stops, so the bias cannot be read at rest.  It is estimated from the radar's own map: the heading is the integrated
    gyro (vertical component through the AHRS tilt) minus a bias b, and b minimises the number of occupied 0.5 m ground cells of the accumulated static radar points (a wrong heading smears every wall seen for
    many seconds).  Tilt stays the AHRS tilt.  No LiDAR is read.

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


BAND = (-0.4, 3.0)        # sensor-relative height band of the static points used by the heading cost (same band as the Phase 6.5 scoring)


def ego_velocities(radar, static_out: list | None = None) -> np.ndarray:
    """per-frame ego velocity; if `static_out` is a list, the Doppler-inlier (static) points of every frame are appended to it (empty array where the fit failed)"""
    xyz, vel, off = radar["xyz"], radar["velocity"], radar["offsets"]
    v = np.full((len(off) - 1, 3), np.nan)
    for f in range(len(off) - 1):
        s = slice(off[f], off[f + 1])
        r = p5odo.scan_lsq(xyz[s].astype(float), vel[s].astype(float))
        if r is not None and r[0] is not None:
            v[f] = r[0]
        if static_out is not None:
            static_out.append(xyz[s][r[1]].astype(float) if r is not None and r[0] is not None else np.zeros((0, 3)))
    for k in range(len(v)):                                            # holes: previous velocity
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else 0.0
    return v


def ego_velocities_prior(radar, static_out: list | None = None, sigma_lat: float = 0.1, sigma_vert: float = 0.1, sigma_floor: float = 0.05) -> np.ndarray:
    """per-frame ego velocity with a GROUND-ROBOT PRIOR: the MAP estimate from the Doppler inliers (the same inliers as ego_velocities) with a zero-mean Gaussian prior on the lateral and vertical components,
        min_v  sum_i (u_i . v + vr_i)^2 / s_r^2 + v_y^2 / sigma_lat^2 + v_z^2 / sigma_vert^2,        s_r = the frame's own residual scale (MAD of the inliers, floor sigma_floor).
    Measured 2026-12-04 (four Super4DR sequences, scored against the LiDAR reference): the free fit has a vertical velocity of 1.1 / 1.0 m/s rms on the two day runs (true: 0.1; the radar sees little elevation
    spread) and a lateral rms of 0.25 m/s on library (true 0.13); well-conditioned frames are dominated by the data, ill-conditioned frames fall back to the prior.  Horizontal ATE canteen 1.45 -> 0.87 m,
    library 4.93 -> 3.59 m, nights unchanged; flat for sigma 0.05-0.2 m/s (0.1 = the measured lateral / vertical speeds of the platform: 0.07-0.18 m/s rms).  Forcing the components to exactly zero is worse
    on the night runs (0.43 -> 1.12 m): the lateral velocity has a real part."""
    xyz, vel, off = radar["xyz"], radar["velocity"], radar["offsets"]
    v = np.full((len(off) - 1, 3), np.nan)
    for f in range(len(off) - 1):
        s = slice(off[f], off[f + 1])
        P, V = xyz[s].astype(float), vel[s].astype(float)
        r = p5odo.scan_lsq(P, V)
        if r is not None and r[0] is not None:
            v0, keep = r
            u = P[keep] / np.linalg.norm(P[keep], axis=1, keepdims=True)
            b = -V[keep]
            sr = max(1.4826 * np.median(np.abs(u @ v0 - b)), sigma_floor)
            A = u.T @ u / sr**2 + np.diag([0.0, 1.0 / sigma_lat**2, 1.0 / sigma_vert**2])
            v[f] = np.linalg.solve(A, u.T @ b / sr**2)
        if static_out is not None:
            static_out.append(P[r[1]] if r is not None and r[0] is not None else np.zeros((0, 3)))
    for k in range(len(v)):                                            # holes: previous velocity
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else 0.0
    return v


def estimate_mount_pitch(R, v, min_speed: float = 0.5) -> float:
    """pitch (rad) of the radar's forward axis relative to the gravity-aligned IMU frame, from radar + IMU only: a ground robot on level ground has ~zero MEAN world vertical velocity, a pitch error of the radar mount
    leaks forward speed into it (v sin(pitch)).  Small angle, one parameter: world-z velocity with a body pitch delta = a.v + delta (v x a)_y, a = third row of R (world z in the body frame); least squares.
    Measured 2026-12-04 (four Super4DR sequences): +3.5 / +3.3 / +1.9 / +4.0 deg; without it the integrated height drifts by 13-34 m (reference height range 4-11 m on the flat campus), with it 1-5 m: 3-D ATE
    canteen 7.73 -> 1.10 m, library 6.43 -> 3.57 m.  The roll is NOT estimated: it is hardly observable from forward motion (estimates -5 / +12 / +4 / +2 deg) and does not change the height drift.
    Assumption: level ground on average (a long net climb would be read as mounting pitch)."""
    ok = np.isfinite(v).all(1) & (np.linalg.norm(v[:, :2], axis=1) > min_speed)
    a = R[ok, 2, :]
    vv = v[ok]
    m = np.cross(vv, a)[:, 1]
    y = (a * vv).sum(1)
    return float(-(m @ y) / (m @ m))


def apply_mount_pitch(R, pitch: float) -> np.ndarray:
    """attitudes with the radar mount pitch removed: R @ Ry(pitch) (the body rotation acts first)"""
    c, s = np.cos(pitch), np.sin(pitch)
    return R @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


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


def _rz(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    Z = np.zeros((len(a), 3, 3))
    Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1], Z[:, 2, 2] = c, -s, s, c, 1.0
    return Z


def gyro_heading(imu, t_scan, R_ahrs, bias_rad_s: float) -> np.ndarray:
    """heading (rad, 0 at the first scan) = integral of the vertical component of the gyro minus the bias; the vertical component is taken through the AHRS attitude"""
    ti = imu["imu_t"]
    g = np.stack([np.interp(t_scan, ti, imu["imu_gyro"][:, k]) for k in range(3)], 1) @ R_IC
    gz = np.einsum("nij,nj->ni", R_ahrs, g)[:, 2] - bias_rad_s
    return np.concatenate([[0.0], np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(t_scan))])


def map_cells(static, R, v, t, vox: float = 0.5, per_frame: int = 40, seed: int = 0) -> int:
    """number of occupied ground cells of the accumulated static points placed with attitude R (smaller = sharper map)"""
    p = integrate(R, v, t)
    rng = np.random.default_rng(seed)
    out = []
    for f, Q in enumerate(static):
        Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
        if len(Q) > per_frame:
            Q = Q[rng.choice(len(Q), per_frame, replace=False)]
        out.append(Q @ R[f].T + p[f])
    W = np.concatenate(out)[:, :2]
    return len(np.unique(np.floor(W / vox).astype(np.int64), axis=0))


def estimate_gyro_bias(imu, t, v, static, R_ahrs, search_deg_s=(-0.5, 0.5)):
    """-> bias (deg/s), cost curve [(b, cells)].  Coarse grid, then a fine grid around the minimum, then a parabola through the minimum's neighbours."""
    tilt = _rz(-np.arctan2(R_ahrs[:, 1, 0], R_ahrs[:, 0, 0])) @ R_ahrs
    yaw0 = np.arctan2(R_ahrs[0, 1, 0], R_ahrs[0, 0, 0])

    def cost(b_deg):
        return map_cells(static, _rz(yaw0 + gyro_heading(imu, t, R_ahrs, np.radians(b_deg))) @ tilt, v, t)

    curve = [(float(b), cost(b)) for b in np.arange(search_deg_s[0], search_deg_s[1] + 1e-9, 0.05)]
    b0 = min(curve, key=lambda r: r[1])[0]
    curve += [(float(b), cost(b)) for b in np.arange(b0 - 0.05, b0 + 0.05 + 1e-9, 0.01) if abs(b - b0) > 1e-9]
    curve.sort()
    fine = [r for r in curve if abs(r[0] - b0) <= 0.05 + 1e-9]
    bs, cs = np.array([r[0] for r in fine]), np.array([r[1] for r in fine], float)
    k = int(np.argmin(cs))
    lo, hi = max(0, k - 2), min(len(bs), k + 3)
    a2, a1, _ = np.polyfit(bs[lo:hi], cs[lo:hi], 2)
    b_hat = float(-a1 / (2 * a2)) if a2 > 0 else float(bs[k])
    return float(np.clip(b_hat, bs[lo], bs[hi - 1])), curve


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
    ap.add_argument("--attitude", choices=("ahrs", "gyro", "gyrobias"), default="ahrs")
    ap.add_argument("--mount-tilt", choices=("none", "pitch"), default=None, help="radar mounting pitch relative to the IMU, estimated from radar + IMU (estimate_mount_pitch); default: pitch for --attitude gyrobias, none otherwise")
    ap.add_argument("--velocity", choices=("free", "prior"), default=None, help="Doppler ego-velocity: free 3-D fit, or with the ground-robot prior (ego_velocities_prior); default: prior for --attitude gyrobias, free otherwise (the Phase 2 / 6.5 results)")
    ap.add_argument("--out", type=Path, default=Path("outputs/phase65"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.seq:
        radar = np.load(a.repo / f"data/super4dr_bag/{s}/radar.npz")
        imu = np.load(a.repo / f"data/super4dr_bag/{s}/lidar_imu.npz")
        t = radar["stamp"]
        static = [] if a.attitude == "gyrobias" else None
        v = (ego_velocities_prior if (a.velocity or ("prior" if a.attitude == "gyrobias" else "free")) == "prior" else ego_velocities)(radar, static)
        extra = {}
        if a.attitude == "gyrobias":
            R_ahrs = attitude(imu, t, "ahrs")
            b, curve = estimate_gyro_bias(imu, t, v, static, R_ahrs)
            tilt = _rz(-np.arctan2(R_ahrs[:, 1, 0], R_ahrs[:, 0, 0])) @ R_ahrs
            R = _rz(np.arctan2(R_ahrs[0, 1, 0], R_ahrs[0, 0, 0]) + gyro_heading(imu, t, R_ahrs, np.radians(b))) @ tilt
            extra = {"gyro_z_bias_deg_s": round(b, 4), "velocity": a.velocity or "prior"}
            if (a.mount_tilt or "pitch") == "pitch":
                pitch = estimate_mount_pitch(R, v)
                R = apply_mount_pitch(R, pitch)
                extra["mount_pitch_deg"] = round(float(np.degrees(pitch)), 2)
        else:
            R = attitude(imu, t, a.attitude)
        p = integrate(R, v, t)
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = R, p
        np.savez(a.out / f"rio_{s}_{a.attitude}.npz", t=t, T=T, v=v)
        m = traj_eval.evaluate(T, reference_at(a.repo, s, t))
        print(json.dumps({"seq": s, "attitude": a.attitude, "frames": m["frames"], "path_m": m["path_m"], "ate_m": m["ate_m"], "rpe100_m": m["rpe_m"], "rpe100_deg": m["rpe_deg"], **extra}), flush=True)


if __name__ == "__main__":
    main()
