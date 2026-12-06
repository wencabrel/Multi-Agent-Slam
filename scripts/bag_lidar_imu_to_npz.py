"""Extract the Hesai LiDAR scans and the IMU of a Super4DR bag to data/super4dr_bag/<seq>/lidar_imu.npz (Phase 6.5).

The LiDAR is used ONLY as a reference sensor for scoring (a reference trajectory and map by scan matching; the bags carry no reference poses) and to calibrate the IMU->car rotation; the method itself
(radar + IMU) never reads it.  The bag is untrusted input: run with `python -I`; checks raise, never repair.

Writes: lid_pts float32 [P, 3] (car frame, every STEP-th scan, PER_SCAN random points with RMIN <= range <= RMAX), lid_off int64 [S+1], lid_stamp / lid_bag_time float64 [S] (header stamp / bag time),
imu_t (header stamp), imu_bag_time, imu_q (x y z w, the IMU's own orientation estimate), imu_gyro, imu_acc [N, 3].

usage: python -I scripts/bag_lidar_imu_to_npz.py --input data/super4dr_bag/canteen/canteen.bag --output data/super4dr_bag/canteen/lidar_imu.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

STEP, PER_SCAN, RMIN, RMAX = 2, 12000, 2.0, 80.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    ts = get_typestore(Stores.ROS1_NOETIC)
    rng = np.random.default_rng(0)
    pts, off, st, bt = [], [0], [], []
    imu = {"t": [], "bt": [], "q": [], "g": [], "a": []}
    with Reader(a.input) as r:
        t0 = r.start_time
        lid = [c for c in r.connections if c.topic == "/hesai/pandar"]
        im = [c for c in r.connections if c.topic == "/imu/data"]
        if not lid or not im:
            raise RuntimeError("missing /hesai/pandar or /imu/data")
        k = 0
        for c, t, raw in r.messages(connections=lid + im):
            m = ts.deserialize_ros1(raw, c.msgtype)
            if c.topic == "/imu/data":
                imu["t"].append(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)
                imu["bt"].append((t - t0) / 1e9)
                imu["q"].append(
                    [m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w]
                )
                imu["g"].append([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
                imu["a"].append(
                    [m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z]
                )
                continue
            k += 1
            if (k - 1) % STEP:
                continue
            if m.header.frame_id != "car" or m.point_step != 48 or m.is_bigendian:
                raise RuntimeError(
                    f"unexpected Hesai message layout: {m.header.frame_id} {m.point_step}"
                )
            d = np.frombuffer(bytes(m.data), np.uint8).reshape(-1, 48)
            xyz = np.stack(
                [
                    d[:, 0:4].copy().view("<f4")[:, 0],
                    d[:, 4:8].copy().view("<f4")[:, 0],
                    d[:, 8:12].copy().view("<f4")[:, 0],
                ],
                1,
            )
            rr = np.linalg.norm(xyz, axis=1)
            ok = np.isfinite(rr) & (rr >= RMIN) & (rr <= RMAX)
            xyz = xyz[ok]
            if len(xyz) > PER_SCAN:
                xyz = xyz[rng.choice(len(xyz), PER_SCAN, replace=False)]
            pts.append(xyz.astype(np.float32))
            off.append(off[-1] + len(xyz))
            st.append(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)
            bt.append((t - t0) / 1e9)
    np.savez(
        a.output,
        lid_pts=np.concatenate(pts),
        lid_off=np.array(off, np.int64),
        lid_stamp=np.array(st),
        lid_bag_time=np.array(bt),
        imu_t=np.array(imu["t"]),
        imu_bag_time=np.array(imu["bt"]),
        imu_q=np.array(imu["q"]),
        imu_gyro=np.array(imu["g"]),
        imu_acc=np.array(imu["a"]),
    )
    print(
        f"{a.input.name}: {len(st)} scans ({off[-1]} points), {len(imu['t'])} IMU samples, duration {bt[-1] - bt[0]:.0f} s"
    )


if __name__ == "__main__":
    main()
