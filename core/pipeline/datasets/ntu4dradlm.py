"""NTU4DRadLM radar loader. Design: docs/design/dataset_loaders.md.

Layout: <root>/<trajectory>/*.bag (ROS1), topic /radar_enhanced_pcl
(sensor_msgs/PointCloud, channels Doppler, Range, Power, Alpha, Beta). Bags of one
trajectory are one session, read in filename order. Timestamps are header stamps.
Points are already x forward, y left, z up (calib_radar_to_rgb.txt).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from core.pipeline.datasets._common import check_pair_args, require, sliding_pairs
from core.types import RadarFrame

DATASET = "ntu4dradlm"
TRAJECTORIES = ("cp", "garden", "loop1", "loop2", "loop3", "nyl")
DEFAULT_TOPIC = "/radar_enhanced_pcl"  # only radar topic in all six (ADR 0006 §2)
CHANNELS = ("Doppler", "Range", "Power", "Alpha", "Beta")
RRV_SOURCE = "Doppler"
RCS_SOURCE = "Power"  # SNR in dB; the dataset has no RCS (ADR 0006 §1)
MSGTYPE = "sensor_msgs/msg/PointCloud"
# Pair time-gap guard: largest normal radar gap is 0.173 s in all six trajectories;
# loop1 has a 17.4 s dropout (dataset_loaders.md). Data-derived bound, not a tuned value.
DEFAULT_MAX_PAIR_DT_S = 1.0


def _rosbags():
    try:
        from rosbags.rosbag1 import Reader
        from rosbags.typesys import Stores, get_typestore
    except ImportError as e:  # pragma: no cover
        raise ImportError("rosbags not installed: pip install rosbags==0.9.22") from e
    return Reader, get_typestore(Stores.ROS1_NOETIC)


def pointcloud_to_frame(msg, frame_id: str, session: str) -> RadarFrame:
    """Convert a deserialized sensor_msgs/PointCloud into a RadarFrame."""
    names = tuple(c.name for c in msg.channels)
    if names != CHANNELS:
        raise ValueError(f"{frame_id}: channels {names} != expected {CHANNELS}")
    n = len(msg.points)
    xyz = np.array([(p.x, p.y, p.z) for p in msg.points], dtype=np.float32).reshape(n, 3)
    extras = {}
    for c in msg.channels:
        v = np.asarray(c.values, dtype=np.float32)
        if v.shape != (n,):
            raise ValueError(f"{frame_id}: channel {c.name} has {v.shape} values for {n} points")
        extras[c.name] = v
    points = np.column_stack([xyz, extras[RRV_SOURCE], extras[RCS_SOURCE]]).astype(np.float32)
    st = msg.header.stamp
    return RadarFrame(
        points=points,
        timestamp=st.sec + st.nanosec * 1e-9,
        frame_id=frame_id,
        dataset=DATASET,
        session=session,
        extras=extras,
    )


class NTU4DRadLMLoader:
    def __init__(self, root: Path | str, trajectory: str, topic: str = DEFAULT_TOPIC) -> None:
        if trajectory not in TRAJECTORIES:
            raise ValueError(
                f"unknown NTU4DRadLM trajectory {trajectory!r}; expected one of {TRAJECTORIES}"
            )
        self.root = require(Path(root), DATASET)
        self.dir = require(self.root / trajectory, DATASET, f"trajectory {trajectory}")
        self.bags = sorted(self.dir.glob("*.bag"))
        if not self.bags:
            raise FileNotFoundError(f"no .bag files in {self.dir}: download {DATASET} first")
        self.trajectory = trajectory
        self.topic = topic
        self.skipped_pairs = 0
        reader_cls, _ = _rosbags()
        self._counts = []
        for b in self.bags:
            with reader_cls(b) as r:
                conns = [c for c in r.connections if c.topic == topic]
                if not conns:
                    raise FileNotFoundError(f"{b}: no {topic} topic (re-download this bag)")
                for c in conns:
                    if c.msgtype != MSGTYPE:
                        raise ValueError(f"{b}: {topic} has type {c.msgtype}, expected {MSGTYPE}")
                self._counts.append(sum(c.msgcount for c in conns))

    def __len__(self) -> int:
        return sum(self._counts)

    def __iter__(self) -> Iterator[RadarFrame]:
        reader_cls, ts = _rosbags()
        idx = 0
        prev_t = -np.inf
        for b in self.bags:
            with reader_cls(b) as r:
                conns = [c for c in r.connections if c.topic == self.topic]
                if not conns:  # rosbags treats connections=[] as "no filter"
                    raise FileNotFoundError(f"{b}: no {self.topic} topic")
                for c, _, raw in r.messages(connections=conns):
                    msg = ts.deserialize_ros1(raw, c.msgtype)
                    frame = pointcloud_to_frame(
                        msg, f"{self.trajectory}/{idx:06d}", self.trajectory
                    )
                    if not frame.timestamp > prev_t:
                        raise ValueError(
                            f"{b.name}: header stamp {frame.timestamp:.6f} not after previous "
                            f"{prev_t:.6f} at session index {idx}"
                        )
                    prev_t = frame.timestamp
                    idx += 1
                    yield frame

    def pairs(
        self, stride: int = 1, max_dt_s: float | None = DEFAULT_MAX_PAIR_DT_S
    ) -> Iterator[tuple[RadarFrame, RadarFrame]]:
        """(source, target) = (frame k, frame k+stride) within this trajectory.

        Pairs spanning more than max_dt_s seconds are skipped and counted in
        self.skipped_pairs (reset on each call)."""
        check_pair_args(stride, max_dt_s)
        self.skipped_pairs = 0

        def _count(_s: RadarFrame, _t: RadarFrame) -> None:
            self.skipped_pairs += 1

        return sliding_pairs(iter(self), stride, max_dt_s, _count)
