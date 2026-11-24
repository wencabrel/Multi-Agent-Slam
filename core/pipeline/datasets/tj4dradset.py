"""TJ4DRadSet radar loader. Design: docs/design/dataset_loaders.md.

Layout: <root>/training/velodyne/<SSFFFF>.bin, float32 N x 8
[X, Y, Z, V_r, Range, Power, Alpha, Beta] (dataset README). Id = 2-digit sequence +
4-digit frame number. The release has no timestamps, so RadarFrame.timestamp is None.
Points are already x forward, y left, z up (Tr_velo_to_cam); native Alpha is clockwise.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from core.pipeline.datasets._common import require
from core.types import RadarFrame

DATASET = "tj4dradset"
COLUMNS = ("X", "Y", "Z", "V_r", "Range", "Power", "Alpha", "Beta")
RRV_SOURCE = "V_r"
RCS_SOURCE = "Power"  # SNR in dB; the dataset has no RCS (ADR 0006 §1)
SPLITS = ("all", "train", "val", "trainval")
_POINT_COLS = [COLUMNS.index(c) for c in ("X", "Y", "Z", RRV_SOURCE, RCS_SOURCE)]
_ROW_BYTES = 4 * len(COLUMNS)


def _check_id(frame_id: str) -> str:
    if len(frame_id) != 6 or not frame_id.isdigit():
        raise ValueError(f"unexpected TJ4DRadSet frame id {frame_id!r} (expected 6 digits SSFFFF)")
    return frame_id


class TJ4DRadSetLoader:
    def __init__(self, root: Path | str, split: str = "all") -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.root = require(Path(root), DATASET)
        self.velodyne = require(self.root / "training" / "velodyne", DATASET, "radar .bin files")
        available = sorted(_check_id(p.stem) for p in self.velodyne.glob("*.bin"))
        if not available:
            raise FileNotFoundError(f"no .bin files in {self.velodyne}: download {DATASET} first")
        if split == "all":
            ids = available
        else:
            listing = require(self.root / "ImageSets" / f"{split}.txt", DATASET, "split file")
            ids = sorted({_check_id(s) for s in listing.read_text().split()})
            missing = sorted(set(ids) - set(available))
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} ids in {split}.txt have no .bin, e.g. {missing[:3]}"
                )
        self.split = split
        self.ids: list[str] = ids

    def __len__(self) -> int:
        return len(self.ids)

    def load(self, frame_id: str) -> RadarFrame:
        path = require(self.velodyne / f"{_check_id(frame_id)}.bin", DATASET)
        size = path.stat().st_size
        if size == 0 or size % _ROW_BYTES:
            raise ValueError(
                f"{path}: size {size} is not a positive multiple of {_ROW_BYTES} bytes"
            )
        a = np.fromfile(path, dtype="<f4").reshape(-1, len(COLUMNS))
        return RadarFrame(
            points=np.ascontiguousarray(a[:, _POINT_COLS]),
            timestamp=None,
            frame_id=frame_id,
            dataset=DATASET,
            session=frame_id[:2],
            extras={name: a[:, k].copy() for k, name in enumerate(COLUMNS)},
        )

    def __getitem__(self, i: int) -> RadarFrame:
        return self.load(self.ids[i])

    def __iter__(self) -> Iterator[RadarFrame]:
        for fid in self.ids:
            yield self.load(fid)

    def pairs(self, stride: int = 1) -> Iterator[tuple[RadarFrame, RadarFrame]]:
        """(source, target) = (frame n, frame n+stride) of the same sequence, both in the split."""
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        present = set(self.ids)
        for fid in self.ids:
            tgt = f"{fid[:2]}{int(fid[2:]) + stride:04d}"
            if tgt in present:
                yield self.load(fid), self.load(tgt)
