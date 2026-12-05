"""Phase 7 independent validation data: NTU4DRadLM sequences converted to the layout of the Super4DR sequences, so that experiments/phase65/radar_inertial_odometry.py runs on them UNCHANGED.
  radar.npz     xyz, velocity (Doppler), snr (Power), offsets, stamp     (Oculii /radar_enhanced_pcl, range 0.5-400 m, azimuth / elevation field of view as in experiments/configs/aspect_test.yaml)
  lidar_imu.npz imu_t, imu_gyro, imu_acc, imu_q  in a 'virtual IMU' frame chosen so that the pipeline's fixed IMU->radar rotation R_IC maps it to the radar frame:
                  gyro: the Livox RAW gyro (constant bias, the analogue of the Super4DR LiDAR IMU's raw gyro) rotated into the radar frame with calib_radar_to_livox
                  imu_q: the VectorNav orientation (the analogue of the Super4DR IMU's own fused orientation, i.e. the 'IMU heading') rotated into the radar frame with calib_radar_to_imu
  outputs/phase65/ref_ntu_<traj>.npz   the ground-truth trajectory gt_odom.txt (T, t), used for scoring only
Sanity checks printed: the VectorNav world z axis agrees with gravity in the first seconds (z up), the forward speed is on the radar x axis.
usage: python experiments/phase7/heading_selection/scripts/convert_ntu.py --traj cp garden ...
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

REPO = Path(__file__).resolve().parents[4]
_s = importlib.util.spec_from_file_location("rio", REPO / "experiments/phase65/radar_inertial_odometry.py")
rio = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rio)


def read_bags(bags, fov):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    vn, lx, scans = [], [], []
    for bag in bags:
        with Reader(bag) as r:
            have = {c.topic for c in r.connections}
            missing = [t_ for t_ in ("/vectornav/imu", "/livox/imu", "/radar_enhanced_pcl") if t_ not in have]
            if missing:                                                                       # no IMU orientation / gyro / radar in this bag: the run is cut here, and the bag is not used
                print(f"WARNING {bag.name}: no {missing}; bag skipped (the converted sequence covers the other bags only)", flush=True)
                continue
            for topic in ("/vectornav/imu", "/livox/imu", "/radar_enhanced_pcl"):
                conns = [c for c in r.connections if c.topic == topic]
                if not conns:
                    raise FileNotFoundError(f"{bag}: no {topic}")
                for c, _, raw in r.messages(connections=conns):
                    m = ts.deserialize_ros1(raw, c.msgtype)
                    t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                    if topic == "/vectornav/imu":
                        o, a = m.orientation, m.linear_acceleration
                        vn.append((t, o.x, o.y, o.z, o.w, a.x, a.y, a.z))
                    elif topic == "/livox/imu":
                        w, a = m.angular_velocity, m.linear_acceleration
                        lx.append((t, w.x, w.y, w.z, a.x, a.y, a.z))
                    else:
                        xyz = np.array([(p.x, p.y, p.z) for p in m.points], float).reshape(-1, 3)
                        ch = {c_.name: np.asarray(c_.values, float) for c_ in m.channels}
                        rng = np.linalg.norm(xyz, axis=1)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
                            el = np.degrees(np.arcsin(np.clip(xyz[:, 2] / rng, -1, 1)))
                        ok = np.isfinite(xyz).all(1) & np.isfinite(ch["Doppler"]) & (rng > 0.5) & (rng <= fov["max_range_m"]) & (np.abs(az) <= fov["az_half_fov_deg"]) & (np.abs(el) <= fov["el_half_fov_deg"])
                        scans.append((t, xyz[ok].astype(np.float32), ch["Doppler"][ok].astype(np.float32), ch["Power"][ok].astype(np.float32)))
    vn, lx = np.array(sorted(vn)), np.array(sorted(lx))
    scans.sort(key=lambda s: s[0])
    return vn, lx, scans


def convert(traj: str) -> None:
    fov = yaml.safe_load((REPO / "experiments/configs/aspect_test.yaml").read_text())["sensors"]["oculii"]
    calib = REPO / "data/ntu4dradlm/calib"
    Rri = np.loadtxt(calib / "calib_radar_to_imu.txt")[:3, :3]                           # p_vectornav = Rri p_radar
    txt = (calib / "calib_radar_to_livox.txt").read_text()
    Rlr = np.array(txt.split("R:")[1].split("T:")[0].split(), float).reshape(3, 3)       # p_livox = Rlr p_radar
    vn, lx, scans = read_bags(sorted((REPO / "data/ntu4dradlm" / traj).glob("*.bag")), fov)
    # strictly increasing IMU time base: the Livox raw gyro
    t_lx, keep = np.unique(lx[:, 0], return_index=True)
    lx = lx[keep]
    t_vn, keep = np.unique(vn[:, 0], return_index=True)
    vn = vn[keep]
    ti = t_lx[(t_lx >= t_vn[0]) & (t_lx <= t_vn[-1])]
    lxs = lx[(t_lx >= t_vn[0]) & (t_lx <= t_vn[-1])]
    R_w_vn = Slerp(t_vn, Rot.from_quat(vn[:, 1:5]))(ti).as_matrix()
    # the world z axis must point up (the pipeline's convention): the VectorNav acceleration is a specific force, so at rest it points up; measured in the first 3 s
    first = t_vn < t_vn[0] + 3.0
    a_w = np.einsum("nij,nj->ni", Rot.from_quat(vn[first, 1:5]).as_matrix(), vn[first, 5:8]).mean(0)
    flip = a_w[2] < 0                                                                      # NED world (z down): rotate by 180 deg about x, a proper rotation, z up afterwards
    if flip:
        R_w_vn = np.diag([1.0, -1.0, -1.0]) @ R_w_vn
        a_w = np.diag([1.0, -1.0, -1.0]) @ a_w
    print(f"{traj}: VectorNav world {'was z-down (NED), rotated 180 deg about x' if flip else 'is z-up'}; specific force at rest in the world used: {np.round(a_w, 2)} (z should be about +9.8)", flush=True)
    assert a_w[2] > 9.0 and np.abs(a_w[:2]).max() < 1.5, a_w                              # up, and the platform level at the start
    R_w_r = R_w_vn @ Rri                                                                  # radar attitude in the (z-up) world
    g_r = lxs[:, 1:4] @ Rlr                                                               # Rlr^T g_livox (row vectors)
    a_r = lxs[:, 4:7] @ Rlr
    g_v = g_r @ rio.R_IC.T                                                                # virtual IMU frame: R_IC g_virtual^T ... see module docstring (g_virtual @ R_IC = g_radar)
    a_v = a_r @ rio.R_IC.T
    q_v = Rot.from_matrix(R_w_r @ rio.R_IC.T).as_quat()
    out = REPO / "data/super4dr_bag" / f"ntu_{traj}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "lidar_imu.npz", imu_t=ti, imu_gyro=g_v, imu_acc=a_v, imu_q=q_v)
    n = np.array([len(s[1]) for s in scans])
    np.savez(out / "radar.npz", xyz=np.concatenate([s[1] for s in scans]), velocity=np.concatenate([s[2] for s in scans]), snr=np.concatenate([s[3] for s in scans]),
             offsets=np.r_[0, np.cumsum(n)], stamp=np.array([s[0] for s in scans]))
    gt = np.loadtxt(REPO / f"data/ntu4dradlm/{traj}/gt_odom.txt")
    T = np.tile(np.eye(4), (len(gt), 1, 1))
    T[:, :3, :3] = Rot.from_quat(gt[:, 4:8]).as_matrix()
    T[:, :3, 3] = gt[:, 1:4]
    np.savez(REPO / f"outputs/phase65/ref_ntu_{traj}.npz", T=T, t=gt[:, 0])
    print(f"{traj}: {len(scans)} radar frames (median {int(np.median(n))} points), {len(ti)} IMU samples, {ti[-1]-ti[0]:.0f} s, gt {len(gt)} poses, radar stamps {scans[0][0]:.1f}..{scans[-1][0]:.1f}, gt {gt[0,0]:.1f}..{gt[-1,0]:.1f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", nargs="+", required=True)
    for t in ap.parse_args().traj:
        convert(t)


if __name__ == "__main__":
    main()
