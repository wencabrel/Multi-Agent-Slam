"""Phase 6: Hesai XT32 scans of a SNAIL session for the LiDAR reference map (run with python -I on the untrusted bag).

Reads /hesai/pandar (sensor_msgs/PointCloud2) of one bag, keeps every STEP-th scan, its points between RMIN and RMAX metres (random PER_SCAN of them), and stores (scan time from the
message header, points in the XT32 frame) in <out>/lidar_<role>.npz.  The reference trajectory utm50r_T_xt32 is the XT32 frame's.

usage: python -I experiments/phase6/snail_lidar_extract.py --bag data/snail_radar/20240113/data3.bag --role S --out <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

STEP, PER_SCAN, RMIN, RMAX = 10, 4000, 3.0, 80.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ts = get_typestore(Stores.ROS1_NOETIC)
    rng = np.random.default_rng(0)
    T, P, S = [], [], []
    n = 0
    with Reader(a.bag) as r:
        conns = [c for c in r.connections if c.topic == "/hesai/pandar"]
        for conn, _t, raw in r.messages(connections=conns):
            n += 1
            if (n - 1) % STEP:
                continue
            m = ts.deserialize_ros1(raw, conn.msgtype)
            off = {f.name: f.offset for f in m.fields}
            buf = np.frombuffer(bytes(m.data), np.uint8).reshape(-1, m.point_step)
            xyz = np.stack([buf[:, off[c] : off[c] + 4].copy().view("<f4")[:, 0] for c in ("x", "y", "z")], 1)
            xyz = xyz[np.isfinite(xyz).all(1)]
            rr = np.linalg.norm(xyz, axis=1)
            xyz = xyz[(rr >= RMIN) & (rr <= RMAX)]
            if len(xyz) > PER_SCAN:
                xyz = xyz[rng.choice(len(xyz), PER_SCAN, replace=False)]
            T.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
            S.append(np.full(len(xyz), len(T) - 1, np.int32))
            P.append(xyz.astype(np.float32))
            if len(T) % 100 == 0:
                print(a.role, "scans kept", len(T), flush=True)
    np.savez(a.out / f"lidar_{a.role}.npz", t=np.array(T), pts=np.concatenate(P), scan=np.concatenate(S))
    print("saved", a.role, len(T), "scans", sum(len(p) for p in P), "points")


if __name__ == "__main__":
    main()
