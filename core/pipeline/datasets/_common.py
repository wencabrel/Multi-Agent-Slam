"""Helpers shared by dataset loaders. Design: docs/design/dataset_loaders.md."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from core.types import RadarFrame


def require(path: Path, dataset: str, what: str = "") -> Path:
    """Return path if it exists, else raise with a download hint (GUIDELINE §8.6)."""
    if not path.exists():
        detail = f" ({what})" if what else ""
        raise FileNotFoundError(
            f"missing {path}{detail}: download {dataset} first (see scripts/download_{dataset}.sh)"
        )
    return path


def check_pair_args(stride: int, max_dt_s: float | None) -> None:
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if max_dt_s is not None and not max_dt_s > 0:
        raise ValueError(f"max_dt_s must be > 0 or None, got {max_dt_s}")


def sliding_pairs(
    frames: Iterable[RadarFrame],
    stride: int,
    max_dt_s: float | None = None,
    on_skip: Callable[[RadarFrame, RadarFrame], None] | None = None,
) -> Iterator[tuple[RadarFrame, RadarFrame]]:
    """(frame k, frame k+stride) for an ordered stream from ONE session.

    If max_dt_s is set, a pair whose timestamps differ by more than max_dt_s (a sensor
    dropout) is skipped and reported through on_skip."""
    check_pair_args(stride, max_dt_s)
    window: deque[RadarFrame] = deque(maxlen=stride + 1)
    for f in frames:
        window.append(f)
        if len(window) == stride + 1:
            src, tgt = window[0], window[-1]
            if src.session != tgt.session:
                raise ValueError(f"pair crosses sessions: {src.frame_id} -> {tgt.frame_id}")
            if max_dt_s is not None:
                if src.timestamp is None or tgt.timestamp is None:
                    raise ValueError(f"max_dt_s set but {src.frame_id} has no timestamp")
                if tgt.timestamp - src.timestamp > max_dt_s:
                    if on_skip is not None:
                        on_skip(src, tgt)
                    continue
            yield src, tgt
