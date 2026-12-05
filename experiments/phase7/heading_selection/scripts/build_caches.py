"""Phase 7: the static-point caches of the real-frame figures, built from the odometry versions (replaces the scratch script that did this by hand).
For every sequence the static points are the Doppler inliers of experiments/phase65/radar_inertial_odometry.ego_velocities_prior; the three versions of the figure differ only in the poses:
    <out>/orig/superdr_<seq>_ahrs_free_ro.npz   poses of rio_<seq>_ahrs_free.npz   (IMU heading, free velocity)
    <out>/committed/superdr_<seq>_gyrobias_ro.npz   poses of rio_<seq>_always.npz   (the bias fix always applied)
    <out>/now/superdr_<seq>_gyrobias_ro.npz         poses of rio_<seq>_gyrobias.npz (held-out selection, the final pipeline)
Cache layout (as heldout_eval): pts [x y z 0 0], offsets, R, p, t, v.
usage (repo root): PYTHONPATH=. python experiments/phase7/heading_selection/scripts/build_caches.py --seq building1 ntu_cp ... --out outputs/phase7/heading_selection/work/caches [--rio-dir outputs/phase65]
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
_s = importlib.util.spec_from_file_location("rio", REPO / "experiments/phase65/radar_inertial_odometry.py")
rio = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rio)

VERSIONS = [("orig", "ahrs_free", "ahrs_free"), ("committed", "always", "gyrobias"), ("now", "gyrobias", "gyrobias")]       # (folder, odometry tag, tag in the cache file name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rio-dir", type=Path, default=REPO / "outputs/phase65")
    a = ap.parse_args()
    for seq in a.seq:
        radar = np.load(REPO / f"data/super4dr_bag/{seq}/radar.npz")
        static = []
        rio.ego_velocities_prior(radar, static)
        off = np.concatenate([[0], np.cumsum([len(s) for s in static])])
        pts = np.concatenate([np.c_[s, np.zeros((len(s), 2))] for s in static]).astype(np.float32)
        for folder, tag, name in VERSIONS:
            z = np.load(a.rio_dir / f"rio_{seq}_{tag}.npz")
            (a.out / folder).mkdir(parents=True, exist_ok=True)
            np.savez(a.out / folder / f"superdr_{seq}_{name}_ro.npz", pts=pts, offsets=off, R=z["T"][:, :3, :3], p=z["T"][:, :3, 3], t=z["t"], v=z["v"] if "v" in z.files else np.zeros((len(z["t"]), 3)))
        print(f"{seq}: caches written under {a.out}", flush=True)


if __name__ == "__main__":
    main()
