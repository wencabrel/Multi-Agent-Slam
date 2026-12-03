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

from core.radar.attitude import GATE_DEFAULT, KP_DEFAULT, causal_lowpass, integrate_mahony

HANDHELD_SPEED_THRESH = 3.0  # m/s; below this median, switch to EM-ICP-yaw mode
HANDHELD_ACC_LP_S, HANDHELD_KP, HANDHELD_GATE = 1.0, 0.5, 0.3  # handheld gravity feedback on the 1 s low-passed accelerometer (nyl ATE 22.0 -> 6.1 m, garden 3.34 -> 2.70 m, cp 1.03 -> 1.04 m)
HANDHELD_EMICP_SCHED = (2.0, 1.5, 1.0, 0.7, 0.5, 0.35, 0.35, 0.35)  # bandwidth schedule (m)


def _em_icp(ps, pt, vs, vt, sched=None):
    """EM-ICP with soft correspondences (Gaussian weights). Beats hard NN-ICP on handheld featureless
    scenes (cp 1.4 m ATE vs hard-ICP 1.7, garden 3.7 vs 4.5). Nyl plateaus (long corridors)."""
    import torch
    from core.radar.losses import weighted_kabsch
    if sched is None:
        sched = HANDHELD_EMICP_SCHED
    B = ps.shape[0]
    Rr = torch.eye(3, device="cuda").expand(B, 3, 3).clone()
    tt = torch.zeros(B, 3, device="cuda")
    p = ps.clone()
    for sg in sched:
        d2 = torch.cdist(p, pt).pow(2).masked_fill(~vt.unsqueeze(1), float("inf"))
        a = torch.softmax(-d2 / (2 * sg * sg), -1)
        q = a @ pt
        dmin = d2.min(-1).values
        w = torch.exp(-dmin / (2 * (3 * sg) ** 2)) * vs.float()
        dR, dt_ = weighted_kabsch(p, q, w)
        Rr = dR @ Rr
        tt = (dR @ tt.unsqueeze(-1)).squeeze(-1) + dt_
        p = p @ dR.transpose(1, 2) + dt_.unsqueeze(1)
    return Rr, tt


def _icp_yaw_rates(cache_dir: Path, traj: str):
    """Per-pair EM-ICP yaw rate (radians) on the preprocessed 256-point cache (handheld mode)."""
    import sys
    sys.path.insert(0, "experiments")
    import run_front_end as R
    cache = R.load_cache(cache_dir, traj)
    n = len(cache["t"]) - 1
    icp_R = np.tile(np.eye(3), (n, 1, 1))
    for b in range(0, n, 200):
        kk = np.arange(b, min(n, b + 200))
        s_ = R.frames(cache, kk, "cuda")
        tg = R.frames(cache, kk + 1, "cuda")
        Rr, _ = _em_icp(s_.points[..., :3], tg.points[..., :3], ~s_.is_duplicate, ~tg.is_duplicate)
        icp_R[kk] = Rr.cpu().numpy()
    yaw = np.arctan2(icp_R[:, 0, 1], icp_R[:, 0, 0])  # icp_R.T yaw (sign verified)
    return np.clip(yaw, -np.radians(10), np.radians(10))



def refine(odom_npz: Path, imu_npz: Path, kp: float, gate: float,
           mode: str = "auto", repo: Path = Path("."), traj: str = "", handheld_attitude: str = "gyro") -> dict:
    """mode: 'auto' (detect by speed), 'vehicle' (gyro + Mahony), 'handheld' (pitch/roll + ICP yaw).  handheld_attitude: 'gyro' (Phase 2: pitch/roll from the gyro alone) or 'gravity' (gravity feedback on the causal
    1 s low-passed accelerometer: nyl ATE 22.0 -> 6.1 m, garden 3.34 -> 2.70 m, cp ATE unchanged 1.04 m, BUT the cp end-to-end map F-score falls 0.311 -> 0.256: the better rotation exposes the vertical drift)."""
    z = np.load(odom_npz)
    t_scan, v, R_orig, p_orig = z["t"], z["v_radar"].copy(), z["R"], z["p"]
    imu = np.load(imu_npz)
    it, gyro, acc = imu["t"], imu["gyro"], imu["acc"]
    STAT_V = 0.2
    moving = np.flatnonzero(np.linalg.norm(np.nan_to_num(v), axis=1) > STAT_V)
    t_move = t_scan[moving[0]] if len(moving) else t_scan[-1]
    still = it < t_move
    bias = gyro[still].mean(0) if still.sum() >= 50 else np.zeros(3)
    g0 = acc[still].mean(0) if still.sum() >= 50 else acc[:200].mean(0)
    # Doppler speed at each IMU sample (interp from scan speeds)
    scan_speed = np.linalg.norm(v, axis=1)
    med_speed = float(np.median(scan_speed))
    if mode == "auto":
        mode = "handheld" if med_speed < HANDHELD_SPEED_THRESH else "vehicle"
    imu_speed = np.interp(it, t_scan, scan_speed)
    if mode == "handheld":
        # Handheld: pitch/roll from the gyro with gravity feedback on the low-passed accelerometer (before 2026-12-03: gyro only, which drifted up to 15 deg on nyl). Replace yaw with ICP.
        from scipy.spatial.transform import Rotation as _Rot
        if handheld_attitude == "gravity":
            acc_lp = causal_lowpass(acc, 1.0 / float(np.median(np.diff(it))), HANDHELD_ACC_LP_S)   # gait accelerations average out; gravity stays
            Rs_gy = integrate_mahony(it, gyro, acc_lp, bias=bias, kp=HANDHELD_KP, gate=HANDHELD_GATE, g0=g0)
        else:
            Rs_gy = integrate_mahony(it, gyro, acc, bias=bias, kp=0.0, gate=gate, g0=g0)
        idx = np.clip(np.searchsorted(it, t_scan), 0, len(it) - 1)
        R_gy = Rs_gy[idx]
        icp_yaw = _icp_yaw_rates(repo, traj)
        R_scan = np.tile(np.eye(3), (len(t_scan), 1, 1)); R_scan[0] = R_gy[0]
        for k in range(len(t_scan) - 1):
            R_inc = R_gy[k].T @ R_gy[k + 1]
            eu = _Rot.from_matrix(R_inc).as_euler("zyx", degrees=False)
            R_inc_new = _Rot.from_euler("zyx", [icp_yaw[k], eu[1], eu[2]]).as_matrix()
            R_scan[k + 1] = R_scan[k] @ R_inc_new
        # EM-ICP's soft correspondences naturally handle scale on handheld -> no Doppler rescale
    else:
        Rs = integrate_mahony(it, gyro, acc, bias=bias, kp=kp, gate=gate, speed=imu_speed, g0=g0)
        idx = np.clip(np.searchsorted(it, t_scan), 0, len(it) - 1)
        R_scan = Rs[idx]
    # Fill velocity holes
    for k in range(len(v)):
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else np.zeros(3)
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
    ap.add_argument("--mode", choices=("auto","vehicle","handheld"), default="auto")
    ap.add_argument("--handheld-attitude", choices=("gyro", "gravity"), default="gyro")
    ap.add_argument("--out-dir", type=Path, default=None, help="default outputs/front_end/rio")
    a = ap.parse_args()
    out = a.out_dir or a.repo.resolve() / "outputs/front_end/rio"
    out.mkdir(parents=True, exist_ok=True)
    for tr in a.traj:
        odom = a.repo / f"outputs/p5_snail/odometry/odom_ntu_{tr}_oculii.npz"
        imu = a.repo / f"outputs/front_end/imu/ntu_{tr}.npz"
        res = refine(odom, imu, a.kp, a.gate, mode=a.mode, repo=a.repo, traj=tr, handheld_attitude=a.handheld_attitude)
        np.savez(
            out / f"ntu_{tr}.npz",
            t=res["t"], p=res["p"], R=res["R"], v_radar=res["v_radar"],
            gyro_bias=res["gyro_bias"],
        )  # fmt: skip
        print(json.dumps({"traj": tr, "n": len(res["t"]), "kp": a.kp, "gate": a.gate}), flush=True)


if __name__ == "__main__":
    main()
