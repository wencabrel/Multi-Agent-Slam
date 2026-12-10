"""Give the radar points that the camera does not see a colour from the coloured LiDAR map.

The radar looks over a wider angle than the RGB camera, so 35-40 % of the radar points fall outside the image and
keep the session colour. Each such point takes the colour of the nearest LiDAR-map point within --radius metres
(the map is coloured by colour_ref_map.py and fill_ref_colours.py). Night sessions: the night camera is almost black
(mean pixel value about 20 of 255), so every point of a session whose measured colours are that dark takes the map
colour instead, which comes from the daytime pass over the same place; the manifest records this.

usage: python scripts/viewer/fill_radar_colours.py outputs/viewer/canteen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ALPHA = 200  # drawn as a colour, not as the fallback (the viewer's threshold is 128)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--radius", type=float, default=3.0)
    ap.add_argument(
        "--dark",
        type=float,
        default=40.0,
        help="mean measured pixel value below which a session counts as night",
    )
    a = ap.parse_args()
    mp = a.scene / "manifest.json"
    man = json.loads(mp.read_text())
    rm = man.get("reference_map") or {}
    own_only = (
        "rgb_file" not in rm
    )  # no coloured LiDAR map (SNAIL): use the seen radar points of the session itself
    if not own_only:
        ref = np.fromfile(a.scene / rm["file"], "<f4").reshape(-1, 3)
        rr = np.fromfile(a.scene / rm["rgb_file"], np.uint8).reshape(-1, 4)
        tree = cKDTree(ref)
    for s in man["sessions"]:
        if not s.get("rgb_file"):
            continue
        d = a.scene / s["dir"]
        P = np.fromfile(d / "pts_fused.f32", "<f4").reshape(-1, 3)
        C = np.fromfile(d / s["rgb_file"], np.uint8).reshape(-1, 4)
        seen = C[:, 3] > 0
        if own_only:
            m = C[:, 3] == 255  # measured by the camera
            ref, rr = P[m], C[m]
            tree = cKDTree(ref)
        filled = seen & (
            C[:, 3] == ALPHA
        )  # a previous run of this script: recompute from the current map
        night = (not own_only) and (
            bool(s.get("rgb_source")) or (seen.any() and C[seen & ~filled, :3].mean() < a.dark)
        )
        dark = night
        want = np.ones(len(C), bool) if dark else (~seen | filled)
        dist, j = tree.query(P[want], distance_upper_bound=a.radius)
        ok = np.isfinite(dist)
        idx = np.where(want)[0][ok]
        C[idx, :3] = rr[j[ok], :3]
        C[idx, 3] = ALPHA
        far = np.where(want)[0][~ok]
        C[far] = 0  # no map neighbour: the viewer's fallback colour (rare)
        C.tofile(d / s["rgb_file"])
        if dark:
            s["rgb_source"] = (
                "LiDAR-map colours from the daytime camera (the night camera is too dark)"
            )
        print(
            f"{a.scene.name}/{s['dir']}: night={bool(dark)} coloured {float((C[:, 3] > 0).mean()):.2f}"
        )
    mp.write_text(json.dumps(man))


if __name__ == "__main__":
    main()
