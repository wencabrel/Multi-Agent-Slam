"""Shared data types. Design: docs/design/dataset_loaders.md."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DATASETS = ("vod", "ntu4dradlm", "super4dr", "tj4dradset", "dual_radar")  # preprocess.md Literal
POINT_COLUMNS = ("x", "y", "z", "rrv", "rcs")


@dataclass
class RadarFrame:
    """One radar scan in the canonical sensor frame (x forward, y left, z up).

    points: [M, 5] float32 (x, y, z, rrv, rcs). What fills rrv/rcs per dataset is
    recorded by each loader's RRV_SOURCE / RCS_SOURCE constants.
    timestamp: sensor header time in seconds, or None if the dataset has none.
    session: continuity unit (NTU trajectory, TJ sequence); pairs never cross it.
    extras: native per-point channels under their native names, each [M].
    """

    points: np.ndarray
    timestamp: float | None
    frame_id: str
    dataset: str
    session: str
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        p = self.points
        if not isinstance(p, np.ndarray) or p.dtype != np.float32:
            raise ValueError(f"{self.frame_id}: points must be a float32 ndarray")
        if p.ndim != 2 or p.shape[1] != len(POINT_COLUMNS):
            raise ValueError(f"{self.frame_id}: points must be [M, 5], got {p.shape}")
        if p.shape[0] == 0:
            raise ValueError(f"{self.frame_id}: frame has no points")
        if not np.isfinite(p).all():
            raise ValueError(f"{self.frame_id}: points contain non-finite values")
        if self.dataset not in DATASETS:
            raise ValueError(f"{self.frame_id}: unknown dataset {self.dataset!r}")
        if self.timestamp is not None and not np.isfinite(self.timestamp):
            raise ValueError(f"{self.frame_id}: timestamp must be finite or None")
        for k, v in self.extras.items():
            if len(v) != p.shape[0]:
                raise ValueError(
                    f"{self.frame_id}: extras[{k!r}] has {len(v)} values, expected {p.shape[0]}"
                )

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])
