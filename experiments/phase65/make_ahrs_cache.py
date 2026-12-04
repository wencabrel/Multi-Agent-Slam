"""Phase 6.5: Phase 6 odometry caches (superdr_<seq>_ro.npz) with the poses of the radar-inertial odometry that uses the IMU's own 3-D attitude (radar_inertial_odometry.py --attitude ahrs).

Everything else is kept from the Phase 6 cache (static radar points `pts` per frame, `offsets`, `t`, `v`): only R and p are replaced, so the fusion (experiments/phase6) runs UNCHANGED on better poses.  Timestamps are
checked to be identical.

usage: PYTHONPATH=. python experiments/phase65/make_ahrs_cache.py --repo . --src <phase6 cache dir> --out <new cache dir> --seq canteen canteen_night
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--attitude", default="ahrs", help="which radar_inertial_odometry.py output to take the poses from: ahrs | gyro | gyrobias")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.seq:
        c = dict(np.load(a.src / f"superdr_{s}_ro.npz"))
        r = np.load(a.repo / f"outputs/phase65/rio_{s}_{a.attitude}.npz")
        if len(c["t"]) != len(r["t"]) or np.abs(c["t"] - r["t"]).max() > 1e-6:
            raise RuntimeError(f"{s}: timestamps differ")
        c["R"], c["p"] = r["T"][:, :3, :3].copy(), r["T"][:, :3, 3].copy()
        np.savez(a.out / f"superdr_{s}_ro.npz", **c)
        print(f"{s}: {len(c['t'])} frames, path {np.linalg.norm(np.diff(c['p'], axis=0), axis=1).sum():.0f} m")


if __name__ == "__main__":
    main()
