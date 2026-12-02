"""Phase 3: Livox scans of NTU4DRadLM cp for the LiDAR ground-truth map (the Super4DR map metrics are against a LiDAR map).  Same as phase6/lidar_extract.py but cp has one bag named cp_<date>.bag (run with python -I).

Reads /livox/lidar (livox_ros_driver/CustomMsg) of all bags of the session in order, keeps every STEP-th scan, its points between RMIN and RMAX metres (random PER_SCAN of them)
and stores (scan time from the message header, points in the Livox frame) in <out>/lidar_<traj>.npz.  The reference trajectory (gt_odom) is the Livox frame's.

usage: python -I experiments/phase6/lidar_extract.py --repo . --traj loop2 --out <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

STEP, PER_SCAN, RMIN, RMAX = 2, 8000, 3.0, 60.0      # denser than phase 6: a 0.25 km loop, the map is scored at 0.3 m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bags = sorted((a.repo / "data/ntu4dradlm" / a.traj).glob("*.bag"))
    ts = get_typestore(Stores.ROS1_NOETIC)
    rng = np.random.default_rng(0)
    T, P, S = [], [], []
    n = 0
    for bag in bags:
        with Reader(bag) as r:
            conns = [c for c in r.connections if c.topic == "/livox/lidar"]
            if not conns:
                continue
            ts.register(get_types_from_msg(conns[0].msgdef, conns[0].msgtype))
            for conn, t_ns, raw in r.messages(connections=conns):
                n += 1
                if (n - 1) % STEP:
                    continue
                m = ts.deserialize_ros1(raw, conn.msgtype)
                xyz = np.array([[q.x, q.y, q.z] for q in m.points], np.float32)
                rr = np.linalg.norm(xyz, axis=1)
                xyz = xyz[(rr >= RMIN) & (rr <= RMAX)]
                if len(xyz) > PER_SCAN:
                    xyz = xyz[rng.choice(len(xyz), PER_SCAN, replace=False)]
                T.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
                S.append(np.full(len(xyz), len(T) - 1, np.int32))
                P.append(xyz)
        print(bag.name, "scans kept", len(T), flush=True)
    np.savez(a.out / f"lidar_{a.traj}.npz", t=np.array(T), pts=np.concatenate(P), scan=np.concatenate(S))
    print("saved", a.traj, len(T), "scans", sum(len(p) for p in P), "points")


if __name__ == "__main__":
    main()
