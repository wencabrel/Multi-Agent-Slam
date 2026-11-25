"""Super4DR self-collected radar loader. Design: docs/design/dataset_loaders.md.

Reads data/super4dr_bag/<seq>/radar.npz written by scripts/bag_to_npz.py from the
original bag (topic /Target_Radar_1, frame_id "car"). The "car" frame is
left-backward-up (measured, see the design doc); the converter rotates points to
x forward, y left, z up, so the loader applies no transform.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from core.pipeline.datasets._common import check_pair_args, sliding_pairs
from core.types import RadarFrame

DATASET = "super4dr"
SEQUENCES = (
    "building1",
    "building2",
    "canteen",
    "canteen_night",
    "gym",
    "library",
    "library_night",
    "parking1",
    "parking2",
    "straight",
)
TOPIC = "/Target_Radar_1"
FRAME_ID = "car"
MSGTYPE = "sensor_msgs/msg/PointCloud2"
# (name, PointField datatype, offset): 7 = FLOAT32, 4 = UINT16. Measured on all bags.
FIELDS = (
    ("x", 7, 0),
    ("y", 7, 4),
    ("z", 7, 8),
    ("velocity", 7, 16),
    ("snr", 7, 20),
    ("power", 7, 24),
    ("valid_flg", 4, 28),
    ("motion_state", 4, 30),
)
POINT_STEP = 32
FLOAT_CHANNELS = ("velocity", "snr", "power")
FLAG_CHANNELS = ("valid_flg", "motion_state")
RRV_SOURCE = "velocity"  # negative = approaching (range rate)
RCS_SOURCE = "snr"  # SNR dB, same meaning as NTU/TJ Power; provisional (design doc)
# p_canonical = R_CANONICAL_FROM_CAR @ p_car: x_c = -y_car, y_c = x_car, z_c = z_car.
R_CANONICAL_FROM_CAR = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
NPZ_NAME = "radar.npz"
NPZ_KEYS = ("xyz", *FLOAT_CHANNELS, *FLAG_CHANNELS, "offsets", "stamp", "bag_time", "meta")
DEFAULT_MAX_PAIR_DT_S = 1.0  # same guard as NTU; normal gap <= 0.074 s (parking1)


class Super4DRLoader:
    def __init__(self, root: Path | str, sequence: str) -> None:
        if sequence not in SEQUENCES:
            raise ValueError(f"unknown Super4DR sequence {sequence!r}; expected one of {SEQUENCES}")
        path = Path(root) / sequence / NPZ_NAME
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}: download super4dr first (scripts/download_super4dr_bag.sh), "
                f"then convert with scripts/bag_to_npz.py"
            )
        with np.load(path, allow_pickle=False) as z:
            missing = [k for k in NPZ_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{path}: missing arrays {missing} (re-run bag_to_npz.py)")
            self._d = {k: z[k] for k in NPZ_KEYS}
        self.meta = json.loads(str(self._d["meta"]))
        off = self._d["offsets"]
        n = len(self._d["xyz"])
        if off[0] != 0 or off[-1] != n or np.any(np.diff(off) < 1):
            raise ValueError(f"{path}: corrupt offsets")
        if np.any(np.diff(self._d["stamp"]) <= 0):
            raise ValueError(f"{path}: stamps not strictly increasing")
        self.sequence = sequence
        self.path = path
        self.skipped_pairs = 0

    def __len__(self) -> int:
        return len(self._d["stamp"])

    def __getitem__(self, i: int) -> RadarFrame:
        if not -len(self) <= i < len(self):
            raise IndexError(i)
        i %= len(self)
        a, b = self._d["offsets"][i], self._d["offsets"][i + 1]
        d = self._d
        extras = {k: d[k][a:b].astype(np.float32) for k in (*FLOAT_CHANNELS, *FLAG_CHANNELS)}
        points = np.column_stack([d["xyz"][a:b], extras[RRV_SOURCE], extras[RCS_SOURCE]])
        return RadarFrame(
            points=points.astype(np.float32),
            timestamp=float(d["stamp"][i]),
            frame_id=f"{self.sequence}/{i:06d}",
            dataset=DATASET,
            session=self.sequence,
            extras=extras,
        )

    def __iter__(self) -> Iterator[RadarFrame]:
        for i in range(len(self)):
            yield self[i]

    def pairs(
        self, stride: int = 1, max_dt_s: float | None = DEFAULT_MAX_PAIR_DT_S
    ) -> Iterator[tuple[RadarFrame, RadarFrame]]:
        """(source, target) = (frame k, frame k+stride); gaps > max_dt_s skipped and counted."""
        check_pair_args(stride, max_dt_s)
        self.skipped_pairs = 0

        def _count(_s: RadarFrame, _t: RadarFrame) -> None:
            self.skipped_pairs += 1

        return sliding_pairs(iter(self), stride, max_dt_s, _count)
