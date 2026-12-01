"""Phase 6: IMU (/imu/data) of a Super4DR self-collected bag -> <out>/imu_<seq>.npz (t, gyro [N,3], acc [N,3]); run with python -I on the untrusted bag.

usage: python -I experiments/phase6/superdr_imu_extract.py --bag data/super4dr_bag/canteen/canteen.bag --seq canteen --out <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ts = get_typestore(Stores.ROS1_NOETIC)
    T, G, A = [], [], []
    with Reader(a.bag) as r:
        conns = [c for c in r.connections if c.topic == "/imu/data"]
        for conn, _t, raw in r.messages(connections=conns):
            m = ts.deserialize_ros1(raw, conn.msgtype)
            T.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
            G.append([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
            A.append([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
    np.savez(a.out / f"imu_{a.seq}.npz", t=np.array(T), gyro=np.array(G), acc=np.array(A))
    print("saved", a.seq, len(T), "imu samples", float(T[-1] - T[0]), "s")


if __name__ == "__main__":
    main()
