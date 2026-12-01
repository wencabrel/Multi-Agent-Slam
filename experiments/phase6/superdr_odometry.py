"""Phase 6: planar radar-inertial odometry for the Super4DR self-collected sequences (Doppler ego-velocity + gyro yaw; no reference inside).

radar.npz (canonical frame, forward +x, z up; scripts/bag_to_npz.py) + the IMU gyro (superdr_imu_extract.py).  Per radar scan: robust least-squares ego-velocity from the Doppler
(radar_odometry.scan_lsq, the same solver as for NTU / SNAIL), inliers = static points.  Heading: gyro z integrated at IMU rate (the vertical axis is shared by the IMU and the radar frame, so no
IMU->radar yaw offset is needed for a ground vehicle), bias = mean over the initial stationary stretch (radar speed < STATIONARY_V) or the median of the stationary frames.  Position:
trapezoidal integration of the world-frame velocity.  Writes <out>/superdr_<seq>_ro.npz with the keys of the NTU / SNAIL caches (pts [x y z snr vr] of the static points, offsets, R, p, t).

usage: python experiments/phase6/superdr_odometry.py --repo . --seq canteen --imu <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("radar_odometry", HERE.parent / "prototypes/p5_snail/radar_odometry.py")
ro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ro)
STATIONARY_V = 0.2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--imu", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    z = np.load(a.repo / f"data/super4dr_bag/{a.seq}/radar.npz", allow_pickle=True)
    xyz, vr, snr, off, t = z["xyz"], z["velocity"], z["snr"], z["offsets"], z["stamp"]
    I = np.load(a.imu / f"imu_{a.seq}.npz")
    n = len(t)
    v = np.full((n, 3), np.nan)
    pts, cnt = [], np.zeros(n, int)
    for f in range(n):
        sl = slice(off[f], off[f + 1])
        res = ro.scan_lsq(xyz[sl], vr[sl]) if off[f + 1] - off[f] >= 6 else None
        if res is None:
            pts.append(np.zeros((0, 5)))
            continue
        v[f], keep = res
        P = np.c_[xyz[sl][keep], snr[sl][keep], vr[sl][keep]]
        pts.append(P)
        cnt[f] = len(P)
    ok = np.isfinite(v).all(1)
    for k in range(3):                                           # hold the last velocity through failed scans
        v[~ok, k] = np.interp(t[~ok], t[ok], v[ok, k])
    speed = np.linalg.norm(v[:, :2], axis=1)
    # gyro bias from the stationary frames at the start (else the median over all stationary frames)
    tg, wz = I["t"], I["gyro"][:, 2]
    stat = speed < STATIONARY_V
    first_move = int(np.argmax(~stat)) if (~stat).any() else n
    if first_move >= 10:
        m = tg < t[first_move - 1]
        bias, where = float(np.mean(wz[m])), f"initial stationary stretch ({first_move} frames, {t[first_move - 1] - t[0]:.1f} s)"
    elif stat.sum() > 20:
        m = np.isin(np.searchsorted(t, tg).clip(0, n - 1), np.flatnonzero(stat))
        bias, where = float(np.median(wz[m])), f"median over {int(stat.sum())} stationary frames"
    else:
        bias, where = float(np.median(wz)), "median of the whole sequence (no stationary stretch)"
    yaw_imu = np.concatenate([[0.0], np.cumsum(0.5 * (wz[1:] + wz[:-1]) * np.diff(tg)) - bias * (tg[1:] - tg[0])])
    yaw = np.interp(t, tg, yaw_imu)
    R = np.zeros((n, 3, 3))
    c, s = np.cos(yaw), np.sin(yaw)
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    vw = np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1)
    p = np.zeros((n, 3))
    p[1:, :2] = np.cumsum(0.5 * (vw[1:] + vw[:-1]) * np.diff(t)[:, None], axis=0)
    a.out.mkdir(parents=True, exist_ok=True)
    allp = np.concatenate(pts)
    offs = np.r_[0, np.cumsum([len(q) for q in pts])]
    np.savez(a.out / f"superdr_{a.seq}_ro.npz", pts=allp, offsets=offs, R=R, p=p, t=t, v=v)
    path = float(np.sum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)))
    print(f"{a.seq}: {n} frames over {t[-1] - t[0]:.0f} s, failed LSQ {int((~ok).sum())}, median inliers {int(np.median(cnt[ok]))}, speed median {np.median(speed):.1f} max {speed.max():.1f} m/s; "
          f"gyro bias {np.degrees(bias):.3f} deg/s from {where}; path {path:.0f} m, end-to-start {np.linalg.norm(p[-1, :2]):.1f} m, net heading {np.degrees(yaw[-1]):.0f} deg; clock check: imu {tg[0] - t[0]:.2f}..{tg[-1] - t[-1]:.2f} s")


if __name__ == "__main__":
    main()
