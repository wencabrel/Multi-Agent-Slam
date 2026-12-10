"""Fill the LiDAR-map points that no camera image saw with the colour of their nearest coloured neighbours.

A map point that lies outside every camera view has no measured colour. This gives it the colour of the closest measured point within --radius metres (repeated --passes times, so colour spreads
a little further each pass) and marks it as INFERRED with alpha 120, against 255 for a camera-measured point. The viewer draws inferred points dimmer. Points still without a colour take that of the nearest coloured point at any distance, marked EXTRAPOLATED (alpha 70, the least reliable). Measured points are never changed, so the script can be run again.

usage: python scripts/viewer/fill_ref_colours.py outputs/viewer/tj4d_seq25 [--radius 2.5 --passes 2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

MEASURED, INFERRED, EXTRAPOLATED = 255, 120, 70


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--radius", type=float, default=2.5)
    ap.add_argument("--passes", type=int, default=2)
    a = ap.parse_args()
    man = json.loads((a.scene / "manifest.json").read_text())
    rm = man["reference_map"]
    xyz = np.fromfile(a.scene / rm["file"], "<f4").reshape(-1, 3)
    rgba = np.fromfile(a.scene / rm["rgb_file"], np.uint8).reshape(-1, 4)
    rgba[(rgba[:, 3] == INFERRED) | (rgba[:, 3] == EXTRAPOLATED)] = (
        0  # start again from the measured points only
    )
    for _ in range(a.passes):
        have = rgba[:, 3] > 0
        todo = np.flatnonzero(~have)
        if not have.any() or not len(todo):
            break
        tree = cKDTree(xyz[have])
        d, i = tree.query(xyz[todo], distance_upper_bound=a.radius)
        ok = np.isfinite(d)
        src = np.flatnonzero(have)[i[ok]]
        rgba[todo[ok], :3] = rgba[src, :3]
        rgba[todo[ok], 3] = INFERRED
    todo = np.flatnonzero(
        rgba[:, 3] == 0
    )  # beyond the radius: nearest coloured point at any distance
    have = rgba[:, 3] > 0
    if len(todo) and have.any():
        _, i = cKDTree(xyz[have]).query(xyz[todo])
        src = np.flatnonzero(have)[i]
        rgba[todo, :3] = rgba[src, :3]
        rgba[todo, 3] = EXTRAPOLATED
    rgba.tofile(a.scene / rm["rgb_file"])
    n = len(rgba)
    print(
        f"{a.scene.name}: measured {np.mean(rgba[:, 3] == MEASURED):.2f}, inferred {np.mean(rgba[:, 3] == INFERRED):.2f}, extrapolated {np.mean(rgba[:, 3] == EXTRAPOLATED):.2f}, none {np.mean(rgba[:, 3] == 0):.2f} of {n}"
    )


if __name__ == "__main__":
    main()
