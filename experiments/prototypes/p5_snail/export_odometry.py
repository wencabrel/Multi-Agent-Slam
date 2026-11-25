"""Pose side: export each session's OWN keyframe odometry for F2 (pre-registered).

Design: docs/design/p5_snail_prototype.md, "Fix attempt F2". Poses are re-expressed relative to
the session's first keyframe (origin, heading 0), so no cross-session information survives —
this is what an odometry front end provides. Here it is oracle odometry (labelled upper bound).

usage: python -I .../export_odometry.py --repo . --variant win150c100 --sessions s1 s2 ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def relative_to_first(xy: np.ndarray, yaw: np.ndarray):
    c, s = np.cos(-yaw[0]), np.sin(-yaw[0])
    R = np.array([[c, -s], [s, c]])
    return (xy - xy[0]) @ R.T, np.angle(np.exp(1j * (yaw - yaw[0])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument(
        "--source",
        choices=("gt", "odom"),
        required=True,
        help="gt: oracle runs; odom: the cache's own (real) odometry",
    )
    a = ap.parse_args()
    v = a.repo.resolve() / "outputs/p5_snail/variants" / a.variant
    for s in a.sessions:
        g = np.load(v / s / ("keyframes_gt.npz" if a.source == "gt" else "keyframes_odom.npz"))
        xy, yaw = relative_to_first(g["xy"], g["yaw"])
        np.savez(v / s / "odometry.npz", xy=xy, yaw=yaw)
        print(s, len(xy))


if __name__ == "__main__":
    main()
