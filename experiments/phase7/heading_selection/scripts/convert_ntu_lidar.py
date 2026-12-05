"""Phase 7: the LiDAR reference structure for the NTU4DRadLM sequences, in the layout the Super4DR scoring code reads (experiments/phase65/killer_demo.lidar_structure / ref_pose_at).
Adds lid_pts, lid_off, lid_stamp to data/super4dr_bag/ntu_<traj>/lidar_imu.npz and REPLACES outputs/phase65/ref_ntu_<traj>.npz by one pose per LiDAR scan.
Frames (everything is scoring-only, no LiDAR is read by the odometry):
  Livox point p_l  ->  canonical radar frame  Xc = Rlr^T (p_l - Tlr)        (calib_radar_to_livox: p_l = Rlr p_r + Tlr)
  stored point        X' = R_CAN^T Xc  so that killer_demo recovers Xc = X' R_CAN^T                      (R_CAN = the 'canonical <- car' matrix the scoring uses)
  reference pose      R' = R_gt Rlr R_CAN,  t' = R_gt Tlr + t_gt   (R_gt, t_gt: the ground-truth pose of the Livox frame, gt_odom.txt, interpolated to the scan stamp), so that
                      world = R' X' + t'  and  ref_pose_at / rio.reference_at give the radar frame's own pose.
The Livox CustomMsg is parsed from the raw bytes (19-byte packed points); at most POINTS_PER_SCAN random points are kept per scan.
usage: python experiments/phase7/heading_selection/scripts/convert_ntu_lidar.py --traj cp loop3 garden
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

REPO = Path(__file__).resolve().parents[4]
R_CAN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
POINTS_PER_SCAN = 4000
PT = np.dtype([("t", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("tag", "u1"), ("line", "u1")])      # 19 bytes, packed


def parse_custom_msg(raw: bytes):
    """Livox CustomMsg (ROS1 serialisation) -> (header stamp in s, points [n, 3] float32)"""
    sec, nsec, flen = np.frombuffer(raw, "<u4", count=3, offset=4)
    o = 16 + int(flen) + 8 + 4 + 1 + 3                                                  # header(seq, stamp, frame_id) + timebase + point_num + lidar_id + rsvd
    n = int(np.frombuffer(raw, "<u4", count=1, offset=o)[0])
    pts = np.frombuffer(raw, PT, count=n, offset=o + 4)
    return float(sec) + float(nsec) * 1e-9, np.stack([pts["x"], pts["y"], pts["z"]], 1)


def convert(traj: str) -> None:
    from rosbags.rosbag1 import Reader

    txt = (REPO / "data/ntu4dradlm/calib/calib_radar_to_livox.txt").read_text()
    Rlr = np.array(txt.split("R:")[1].split("T:")[0].split(), float).reshape(3, 3)
    Tlr = np.array(txt.split("T:")[1].split(), float)
    imu_path = REPO / "data/super4dr_bag" / f"ntu_{traj}" / "lidar_imu.npz"
    imu = dict(np.load(imu_path))
    t0, t1 = float(imu["imu_t"][0]), float(imu["imu_t"][-1])                            # the converted sequence's time span (bags without all topics were skipped there)
    rng = np.random.default_rng(0)
    stamps, scans = [], []
    for bag in sorted((REPO / "data/ntu4dradlm" / traj).glob("*.bag")):
        with Reader(bag) as r:
            conns = [c for c in r.connections if c.topic == "/livox/lidar"]
            if not conns:
                continue
            for c, _, raw in r.messages(connections=conns):
                t, X = parse_custom_msg(bytes(raw))
                if not (t0 <= t <= t1):
                    continue
                X = X[np.isfinite(X).all(1) & (np.linalg.norm(X, axis=1) > 0.5)].astype(np.float64)
                if len(X) > POINTS_PER_SCAN:
                    X = X[rng.choice(len(X), POINTS_PER_SCAN, replace=False)]
                Xc = (X - Tlr) @ Rlr                                                    # Rlr^T (p_l - Tlr) as row vectors
                scans.append(((Xc @ R_CAN).astype(np.float32)))                         # X' = R_CAN^T Xc
                stamps.append(t)
    order = np.argsort(stamps)
    stamps = np.array(stamps)[order]
    scans = [scans[i] for i in order]
    gt = np.loadtxt(REPO / f"data/ntu4dradlm/{traj}/gt_odom.txt")
    keep = (stamps >= gt[0, 0]) & (stamps <= gt[-1, 0])
    stamps, scans = stamps[keep], [s for s, k in zip(scans, keep) if k]
    Rg = Slerp(gt[:, 0], Rot.from_quat(gt[:, 4:8]))(stamps).as_matrix()
    tg = np.stack([np.interp(stamps, gt[:, 0], gt[:, 1 + k]) for k in range(3)], 1)
    T = np.tile(np.eye(4), (len(stamps), 1, 1))
    T[:, :3, :3] = Rg @ Rlr @ R_CAN
    T[:, :3, 3] = np.einsum("nij,j->ni", Rg, Tlr) + tg
    imu["lid_pts"] = np.concatenate(scans)
    imu["lid_off"] = np.r_[0, np.cumsum([len(s) for s in scans])].astype(np.int64)
    imu["lid_stamp"] = stamps
    np.savez(imu_path, **imu)
    np.savez(REPO / f"outputs/phase65/ref_ntu_{traj}.npz", T=T, t=stamps)
    print(f"{traj}: {len(scans)} LiDAR scans ({int(np.median([len(s) for s in scans]))} points each), reference poses {len(T)}, stamps {stamps[0]:.1f}..{stamps[-1]:.1f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", nargs="+", required=True)
    for t in ap.parse_args().traj:
        convert(t)


if __name__ == "__main__":
    main()
