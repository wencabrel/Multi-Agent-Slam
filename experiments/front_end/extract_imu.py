"""Extract the NTU4DRadLM Livox raw IMU (/livox/imu) per trajectory, rotated into the radar frame.

radar_odometry.py's convention: p_l = Rlr p_r (calib_radar_to_livox.txt), Livox IMU axes == Livox point
frame, so R_radar_imu = Rlr.T and x_radar = x_imu @ R_radar_imu.T. IMU-only bag pass (rosbags reads
interleaved topics ~100x slower, see radar_odometry._read).
Output: outputs/front_end/imu/ntu_<traj>.npz  t [M], gyro [M, 3] (rad/s), acc [M, 3] (m/s^2, +g up).

usage: python -I experiments/front_end/extract_imu.py --repo . --traj loop2 loop3 ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def extract(repo: Path, traj: str) -> dict:
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    txt = (repo / "data/ntu4dradlm/calib/calib_radar_to_livox.txt").read_text()
    Rlr = np.array(txt.split("R:")[1].split("T:")[0].split(), float).reshape(3, 3)
    ts, rows = get_typestore(Stores.ROS1_NOETIC), []
    for bag in sorted((repo / "data/ntu4dradlm" / traj).glob("*.bag")):
        with Reader(bag) as r:
            conns = [c for c in r.connections if c.topic == "/livox/imu"]
            if not conns:  # rosbags treats connections=[] as "no filter"
                raise FileNotFoundError(f"{bag}: no /livox/imu")
            for c, _, raw in r.messages(connections=conns):
                m = ts.deserialize_ros1(raw, c.msgtype)
                w, a = m.angular_velocity, m.linear_acceleration
                rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, w.x, w.y, w.z, a.x, a.y, a.z))
    x = np.array(sorted(rows))
    out = repo / "outputs/front_end/imu"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"ntu_{traj}.npz", t=x[:, 0], gyro=x[:, 1:4] @ Rlr, acc=x[:, 4:7] @ Rlr)
    return dict(traj=traj, samples=len(x), rate_hz=round(len(x) / (x[-1, 0] - x[0, 0]), 1),
                acc_norm_median=float(np.median(np.linalg.norm(x[:, 4:7], axis=1))))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--traj", nargs="+", required=True)
    a = ap.parse_args()
    for tr in a.traj:
        print(json.dumps(extract(a.repo.resolve(), tr)), flush=True)


if __name__ == "__main__":
    main()
