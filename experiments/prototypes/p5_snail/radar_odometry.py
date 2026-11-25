"""Real (non-oracle) radar-inertial odometry for the association prototype ("Doppler + IMU").

Pre-registered in docs/design/p5_snail_prototype.md ("Limit 1"). No ground truth inside:
  * per radar scan: robust least-squares ego-velocity from Doppler, v = argmin sum (vr + u.v)^2,
    two 3-sigma rejection passes + degeneracy check (ported from Radar-Lidar scripts/radar_diag.py
    scan_lsq, same author's project); inliers = static points;
  * orientation: gyro integration in the radar frame (exponential map at IMU rate), gyro bias = mean
    over the initial stationary period (radar speed < 0.2 m/s), initial roll/pitch from gravity,
    yaw 0;
  * position: trapezoidal integration of world-frame velocity between scans.
IMU -> radar rotation: SNAIL from the official extrinsics (aspect_test.yaml: X36D -> body -> Oculii);
NTU: default IMU is the Livox built-in raw IMU (/livox/imu) via calib_radar_to_livox.txt (p_l = R p_r;
Livox IMU axes == Livox point frame, verified: yaw-axis rate corr 0.9956 vs VectorNav). The VectorNav
(/vectornav/imu, calib_radar_to_imu.txt) publishes filter-COMPENSATED rates whose bias wanders
+-0.4 deg/s over minutes (measured 2026-11-25 vs gt_odom and GPS course: 100 deg heading excursions on
loop1), while the Livox raw bias is constant (-0.02..-0.08 deg/s per 60 s window). Writes per session
odom_<name>.npz: t, p [N,3], R [N,3,3], v_radar [N,3], n_inliers [N].

usage: python -I .../radar_odometry.py --repo . snail --role R
       python -I .../radar_odometry.py --repo . ntu --traj loop1 [--imu livox|vectornav]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

STATIONARY_V = 0.2


def scan_lsq(xyz: np.ndarray, vr: np.ndarray):
    """Robust radar ego-velocity (radar frame). Returns (v, inlier mask) or None."""
    u = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    keep = np.ones(len(vr), bool)
    v = None
    for _ in range(2):
        if keep.sum() < 3:
            return None
        U, b = u[keep], -vr[keep]
        A = U.T @ U
        w = np.linalg.eigvalsh(A)
        if w[0] < 1e-6 * w[2]:
            return None
        v = np.linalg.solve(A, U.T @ b)
        e = np.abs(u @ v + vr)
        thr = max(3 * 1.4826 * np.median(e[keep]), 0.1)
        new = e <= thr
        if (new == keep).all():
            break
        keep = new
    return v, keep


def expm_so3(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


def gravity_align(g: np.ndarray) -> np.ndarray:
    """Rotation R_w_r (yaw 0) such that R_w_r @ g_hat = +z (accelerometer measures +g up)."""
    a = g / np.linalg.norm(g)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, z)
    s, c = np.linalg.norm(v), a @ z
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s**2)


def integrate(scan_t, scan_v, imu_t, gyro_r, acc_r, estimate_bias=True):
    """scan_v: radar-frame velocity per scan (nan rows = failed). gyro/acc already in radar frame."""
    moving = np.flatnonzero(np.linalg.norm(np.nan_to_num(scan_v), axis=1) > STATIONARY_V)
    t_move = scan_t[moving[0]] if len(moving) else scan_t[-1]
    still = imu_t < t_move
    if not estimate_bias:  # sensor already publishes filter-compensated rates (NTU VectorNav)
        g0 = acc_r[still].mean(0) if still.sum() >= 50 else acc_r[: min(200, len(acc_r))].mean(0)
        bias = np.zeros(3)
        info = dict(
            stationary_imu_samples=int(still.sum()), bias_from_stationary=False, bias_disabled=True
        )
    elif still.sum() < 50:  # no usable stationary start
        bias, g0 = np.zeros(3), acc_r[: min(200, len(acc_r))].mean(0)
        info = dict(stationary_imu_samples=int(still.sum()), bias_from_stationary=False)
    else:
        bias, g0 = gyro_r[still].mean(0), acc_r[still].mean(0)
        info = dict(stationary_imu_samples=int(still.sum()), bias_from_stationary=True)
    R = gravity_align(g0)
    Rs = np.empty((len(imu_t), 3, 3))
    Rs[0] = R
    for k in range(1, len(imu_t)):
        dt = imu_t[k] - imu_t[k - 1]
        R = R @ expm_so3((gyro_r[k - 1] - bias) * dt)
        Rs[k] = R
    idx = np.clip(np.searchsorted(imu_t, scan_t), 0, len(imu_t) - 1)
    R_scan = Rs[idx]
    v = scan_v.copy()
    for k in range(len(v)):  # failed scans hold the previous velocity
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else 0.0
    vw = np.einsum("nij,nj->ni", R_scan, v)
    p = np.zeros((len(scan_t), 3))
    for k in range(1, len(scan_t)):
        p[k] = p[k - 1] + 0.5 * (vw[k - 1] + vw[k]) * (scan_t[k] - scan_t[k - 1])
    info["gyro_bias_rad_s"] = bias.tolist()
    return p, R_scan, info


def process_scan(xyz, vr, pw, fov, height=(-3.0, 3.0)):
    """One scan -> (radar-frame velocity or nan, Doppler-inlier static points [n, 5] float32).
    Done at read time so raw scans are never all held in memory (crash on 2026-11-25)."""
    rng = np.linalg.norm(xyz, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        el = np.degrees(np.arcsin(np.clip(xyz[:, 2] / rng, -1, 1)))
    ok = np.isfinite(xyz).all(1) & np.isfinite(vr) & (rng > 0.5) & (rng <= fov["max_range_m"])
    ok &= (np.abs(az) <= fov["az_half_fov_deg"]) & (np.abs(el) <= fov["el_half_fov_deg"])
    res = scan_lsq(xyz[ok], vr[ok]) if ok.sum() >= 3 else None
    if res is None:
        return np.full(3, np.nan), np.zeros((0, 5), np.float32)
    sel = np.flatnonzero(ok)[res[1]]  # Doppler-consistent = static (no oracle)
    sel = sel[(xyz[sel, 2] >= height[0]) & (xyz[sel, 2] <= height[1])]
    return res[0], np.c_[xyz[sel], pw[sel], rng[sel]].astype(np.float32)


def _read(bag_paths, radar_topic, imu_topic, fields_fn, fov):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    scans, imu = [], []
    # Two passes per bag (IMU, then radar): reading both interleaved topics in one pass made rosbags
    # re-read chunks (benchmark: 79 msg/s vs 13,759 radar msgs in 3 s alone; 2026-11-25).
    for bag in bag_paths:
        with Reader(bag) as r:
            for topic in (imu_topic, radar_topic):
                conns = [c for c in r.connections if c.topic == topic]
                if not conns:  # rosbags treats connections=[] as "no filter"
                    raise FileNotFoundError(f"{bag}: no {topic}")
                for c, _, raw in r.messages(connections=conns):
                    m = ts.deserialize_ros1(raw, c.msgtype)
                    t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                    if topic == imu_topic:
                        w, a = m.angular_velocity, m.linear_acceleration
                        imu.append((t, w.x, w.y, w.z, a.x, a.y, a.z))
                    else:
                        v, pts = process_scan(*fields_fn(m), fov)
                        scans.append((t, v, pts))
    imu = np.array(sorted(imu))
    scans.sort(key=lambda s: s[0])
    return scans, imu


def run(scans, imu, R_radar_imu, estimate_bias=True):
    """scans: [(t, v_radar or nan, static points)] already processed at read time."""
    t = np.array([s[0] for s in scans])
    v = np.array([s[1] for s in scans])
    pts = [s[2] for s in scans]
    gyro = imu[:, 1:4] @ R_radar_imu.T
    acc = imu[:, 4:7] @ R_radar_imu.T
    p, R, info = integrate(t, v, imu[:, 0], gyro, acc, estimate_bias)
    info.update(scans=len(t), lsq_failed=int(np.isnan(v[:, 0]).sum()))
    return (
        dict(
            t=t,
            p=p,
            R=R,
            v_radar=v,
            n_inliers=np.array([len(x) for x in pts]),
            pts=np.concatenate(pts),
            offsets=np.r_[0, np.cumsum([len(x) for x in pts])],
        ),
        info,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    sp = ap.add_subparsers(dest="ds", required=True)
    a1 = sp.add_parser("snail")
    a1.add_argument("--role", required=True)
    a2 = sp.add_parser("ntu")
    a2.add_argument("--traj", required=True)
    a2.add_argument("--imu", choices=("livox", "vectornav"), default="livox")
    a = ap.parse_args()
    repo = a.repo.resolve()
    ext = yaml.safe_load((repo / "experiments/configs/aspect_test.yaml").read_text())
    fov = ext["sensors"]["oculii"]
    out = repo / "outputs/p5_snail/odometry"
    out.mkdir(parents=True, exist_ok=True)
    if a.ds == "snail":
        cfg = yaml.safe_load((repo / "experiments/configs/p5_snail.yaml").read_text())
        seq = cfg["sessions"][a.role]
        bR_xt = np.array(ext["body_R_xt32"], float)
        bR_x36 = bR_xt @ np.array(ext["x36d_R_xt32"], float).T
        bR_oc = bR_x36 @ np.array(fov["x36d_R_sensor"]["default"], float)
        R_radar_imu = bR_oc.T @ bR_x36  # X36D frame -> Oculii frame

        def fields(m):
            f = {x.name: x.offset for x in m.fields}
            n = m.width * m.height
            dt = np.dtype(
                dict(
                    names=["x", "y", "z", "d", "p"],
                    formats=["<f4"] * 5,
                    offsets=[f["x"], f["y"], f["z"], f["Doppler"], f["Power"]],
                    itemsize=m.point_step,
                )
            )
            arr = np.frombuffer(m.data, dt, count=n)
            xyz = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(float)
            return xyz, arr["d"].astype(float), arr["p"].astype(float)

        scans, imu = _read(
            [repo / cfg["data_root"] / f"{seq}.bag"], fov["topic"], "/x36d/imu_raw", fields, fov
        )
        name = f"snail_{a.role}_oculii"
    else:
        if a.imu == "vectornav":
            Rri = np.loadtxt(repo / "data/ntu4dradlm/calib/calib_radar_to_imu.txt")[:3, :3]
            R_radar_imu = Rri.T  # p_imu = Rri p_radar
            imu_topic = "/vectornav/imu"
        else:
            txt = (repo / "data/ntu4dradlm/calib/calib_radar_to_livox.txt").read_text()
            Rlr = np.array(txt.split("R:")[1].split("T:")[0].split(), float).reshape(3, 3)
            R_radar_imu = Rlr.T  # p_l = Rlr p_r; Livox IMU axes == Livox point frame
            imu_topic = "/livox/imu"

        def fields(m):
            xyz = np.array([(p.x, p.y, p.z) for p in m.points], float).reshape(-1, 3)
            ch = {c.name: np.asarray(c.values, float) for c in m.channels}
            return xyz, ch["Doppler"], ch["Power"]

        bags = sorted((repo / "data/ntu4dradlm" / a.traj).glob("*.bag"))
        scans, imu = _read(bags, "/radar_enhanced_pcl", imu_topic, fields, fov)
        name = f"ntu_{a.traj}_oculii" + ("_vn" if a.imu == "vectornav" else "")
    # Raw gyros (SNAIL X36D, NTU Livox): bias = stationary-start mean. NTU VectorNav rates are already
    # filter-compensated (its stationary-start mean is a transient), so no bias is subtracted there.
    raw = a.ds == "snail" or a.imu == "livox"
    res, info = run(scans, imu, R_radar_imu, estimate_bias=raw)
    info["imu"] = "x36d_raw" if a.ds == "snail" else a.imu
    np.savez(out / f"odom_{name}.npz", **res)
    print(json.dumps({"session": name, **info}), flush=True)


if __name__ == "__main__":
    main()
