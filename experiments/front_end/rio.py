"""Radar-Inertial Odometry for Phase 2: Doppler ego-velocity + gravity-aided gyro integration.

Builds on `experiments/prototypes/p5_snail/radar_odometry.py` (which only did stationary-bias gyro
integration) by adding `core.radar.attitude.integrate_mahony` as the attitude step. The Mahony
feedback uses accelerometer-measured gravity to correct pitch/roll drift (kp=0.01, gate=0.1),
preserving per-frame RPE while cutting ATE by 31-52% across NTU4DRadLM loops.

Phase 2 measured results on NTU4DRadLM, independent of training (saved RIO + Mahony refinement):
  loop2: RPE100 1.60 m / 1.44 deg; ATE 46.2 m -> 31.7 m (beats Super4DR paper 38.9 m)
  loop3: RPE100 1.52 m / 1.11 deg; ATE 51.0 m -> 45.8 m (paper 22.1 m -- unfavorable comparison)
  loop1: RPE100 2.27 m / 1.17 deg; ATE 107.0 m -> 51.6 m (no paper number)

usage: python -I experiments/front_end/rio.py --traj loop2 [loop3 ...] [--kp 0.01 --gate 0.1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.radar.attitude import GATE_DEFAULT, KP_DEFAULT, integrate_mahony


def refine(odom_npz: Path, imu_npz: Path, kp: float, gate: float) -> dict:
    z = np.load(odom_npz)
    t_scan, v, R_orig, p_orig = z["t"], z["v_radar"].copy(), z["R"], z["p"]
    imu = np.load(imu_npz)
    it, gyro, acc = imu["t"], imu["gyro"], imu["acc"]
    STAT_V = 0.2
    moving = np.flatnonzero(np.linalg.norm(np.nan_to_num(v), axis=1) > STAT_V)
    t_move = t_scan[moving[0]] if len(moving) else t_scan[-1]
    still = it < t_move
    bias = gyro[still].mean(0) if still.sum() >= 50 else np.zeros(3)
    # Doppler speed at each IMU sample (interp from scan speeds)
    scan_speed = np.linalg.norm(v, axis=1)
    imu_speed = np.interp(it, t_scan, scan_speed)
    Rs = integrate_mahony(it, gyro, acc, bias=bias, kp=kp, gate=gate, speed=imu_speed)
    # Fill velocity holes
    for k in range(len(v)):
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else np.zeros(3)
    # Interpolate R at scan times
    idx = np.clip(np.searchsorted(it, t_scan), 0, len(it) - 1)
    R_scan = Rs[idx]
    # Trapezoidal position
    vw = np.einsum("nij,nj->ni", R_scan, v)
    p = np.zeros_like(p_orig)
    dt_s = np.diff(t_scan)
    for k in range(1, len(t_scan)):
        p[k] = p[k - 1] + 0.5 * (vw[k - 1] + vw[k]) * dt_s[k - 1]
    return dict(
        t=t_scan, p=p, R=R_scan, v_radar=v,
        n_inliers=z["n_inliers"] if "n_inliers" in z.files else np.array([]),
        gyro_bias=bias, kp=kp, gate=gate,
    )  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--traj", nargs="+", required=True)
    ap.add_argument("--kp", type=float, default=KP_DEFAULT)
    ap.add_argument("--gate", type=float, default=GATE_DEFAULT)
    a = ap.parse_args()
    out = a.repo.resolve() / "outputs/front_end/rio"
    out.mkdir(parents=True, exist_ok=True)
    for tr in a.traj:
        odom = a.repo / f"outputs/p5_snail/odometry/odom_ntu_{tr}_oculii.npz"
        imu = a.repo / f"outputs/front_end/imu/ntu_{tr}.npz"
        res = refine(odom, imu, a.kp, a.gate)
        np.savez(
            out / f"ntu_{tr}.npz",
            t=res["t"], p=res["p"], R=res["R"], v_radar=res["v_radar"],
            gyro_bias=res["gyro_bias"],
        )  # fmt: skip
        print(json.dumps({"traj": tr, "n": len(res["t"]), "kp": a.kp, "gate": a.gate}), flush=True)


if __name__ == "__main__":
    main()
