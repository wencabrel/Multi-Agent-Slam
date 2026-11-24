"""Evaluation-only reference trajectories and GPS. Design: docs/design/dataset_loaders.md.

NEVER import this from core/descriptors or core/clusters (GUIDELINE §8.5): the
method gets no GT poses and no GPS. Used by the Phase 1.5 audit and for scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.pipeline.datasets._common import require

NTU_GPS_TOPIC = "/ublox/fix"
# SNAIL Radar: poses are of the Hesai XT32 frame, which is left-backward-up relative to
# the platform (snail-radar.github.io/docs/calibration.html); radars are forward-left-up.
# Platform heading = yaw(XT32) + SNAIL_XT32_TO_FORWARD_YAW. Checked on all 24 SUV
# sequences: yaw-vs-motion offset +90.4..+91.3 deg (docs/design/fov_geometry.md).
SNAIL_XT32_TO_FORWARD_YAW = -np.pi / 2


@dataclass
class ReferenceTrajectory:
    t: np.ndarray  # [K] seconds, strictly increasing
    xyz: np.ndarray  # [K, 3]
    quat_xyzw: np.ndarray  # [K, 4]


@dataclass
class GpsTrack:
    t: np.ndarray  # [K] header stamps, seconds
    lat: np.ndarray  # [K] degrees
    lon: np.ndarray  # [K] degrees
    alt: np.ndarray  # [K] metres
    status: np.ndarray  # [K] NavSatStatus.status (-1 = no fix)


def read_gt_odom(path: Path | str) -> ReferenceTrajectory:
    """NTU4DRadLM gt_odom.txt: '# timestamp tx ty tz qx qy qz qw'."""
    return _read_tum(require(Path(path), "ntu4dradlm", "gt_odom.txt"))


def read_snail_full_traj(path: Path | str) -> ReferenceTrajectory:
    """SNAIL Radar full_trajs/<seq>/utm50r_T_xt32.txt: 't x y z qx qy qz qw' (UTM 50N)."""
    return _read_tum(require(Path(path), "snail_radar", "full_trajs/<seq>/utm50r_T_xt32.txt"))


def _read_tum(path: Path) -> ReferenceTrajectory:
    a = np.loadtxt(path, comments="#", ndmin=2)
    if a.shape[1] != 8:
        raise ValueError(f"{path}: expected 8 columns, got {a.shape[1]}")
    if len(a) < 2:
        raise ValueError(f"{path}: fewer than 2 poses")
    if not np.isfinite(a).all():
        raise ValueError(f"{path}: non-finite values")
    dt = np.diff(a[:, 0])
    if np.any(dt <= 0):
        i = int(np.flatnonzero(dt <= 0)[0])
        raise ValueError(f"{path}: timestamps not strictly increasing at row {i + 1}")
    q = a[:, 4:8]
    norms = np.linalg.norm(q, axis=1)
    if np.any(np.abs(norms - 1.0) > 1e-3):
        raise ValueError(
            f"{path}: quaternions not unit norm (max dev {np.abs(norms - 1).max():.2e})"
        )
    return ReferenceTrajectory(t=a[:, 0], xyz=a[:, 1:4], quat_xyzw=q / norms[:, None])


def read_ntu_gps(trajectory_dir: Path | str, topic: str = NTU_GPS_TOPIC) -> GpsTrack:
    """All NavSatFix messages of one NTU trajectory, bags in filename order, header stamps."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    d = require(Path(trajectory_dir), "ntu4dradlm")
    bags = sorted(d.glob("*.bag"))
    if not bags:
        raise FileNotFoundError(f"no .bag files in {d}: download ntu4dradlm first")
    ts = get_typestore(Stores.ROS1_NOETIC)
    rows = []
    for b in bags:
        with Reader(b) as r:
            conns = [c for c in r.connections if c.topic == topic]
            if not conns:
                continue  # rosbags treats connections=[] as "no filter": never pass it
            for c in conns:
                if c.msgtype != "sensor_msgs/msg/NavSatFix":
                    raise ValueError(f"{b}: {topic} has type {c.msgtype}, expected NavSatFix")
            for c, _, raw in r.messages(connections=conns):
                m = ts.deserialize_ros1(raw, c.msgtype)
                st = m.header.stamp
                rows.append(
                    (
                        st.sec + st.nanosec * 1e-9,
                        m.latitude,
                        m.longitude,
                        m.altitude,
                        m.status.status,
                    )
                )
    if not rows:
        raise FileNotFoundError(f"{d}: no {topic} messages in any bag (this trajectory has no GPS)")
    a = np.asarray(rows, dtype=np.float64)
    order = np.argsort(a[:, 0], kind="stable")
    if not np.array_equal(order, np.arange(len(a))):
        raise ValueError(f"{d}: GPS header stamps are not in bag order")
    return GpsTrack(
        t=a[:, 0], lat=a[:, 1], lon=a[:, 2], alt=a[:, 3], status=a[:, 4].astype(np.int64)
    )
