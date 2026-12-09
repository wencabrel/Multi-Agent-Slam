"""Make a scene's LiDAR reference map appear progressively.

Each reference-map point gets a birth time: the first moment any session's
trajectory comes within --radius metres of it. The map file is re-sorted by
birth time and a ref_birth.f32 is written next to it, which the viewer uses to
draw only the part of the map the vehicle has already driven past.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--radius", type=float, default=40.0)
    ap.add_argument("--stage", default="fused")
    a = ap.parse_args()
    mf = a.scene / "manifest.json"
    man = json.loads(mf.read_text())
    ref = np.fromfile(a.scene / man["reference_map"]["file"], "<f4").reshape(-1, 3)
    birth = np.full(len(ref), np.inf, np.float32)
    for s in man["sessions"]:
        d = a.scene / s["dir"]
        tr = np.fromfile(d / f"traj_{a.stage}.f32", "<f4").reshape(-1, 3)[:, :2]
        ft = np.fromfile(d / "frame_t.f32", "<f4")
        keep = np.arange(0, len(ft), max(1, len(ft) // 1500))
        tree = cKDTree(tr[keep])
        k = min(len(keep), 400)
        dist, idx = tree.query(ref[:, :2], k=k, distance_upper_bound=a.radius)
        idx = np.where(np.isfinite(dist), idx, len(keep))
        first = idx.min(1)  # keep is time-ordered, so the smallest index is the earliest visit
        t = np.where(first < len(keep), ft[keep][np.minimum(first, len(keep) - 1)], np.inf)
        birth = np.minimum(birth, t.astype(np.float32))
    tmax = max(
        float(np.fromfile(a.scene / s["dir"] / "frame_t.f32", "<f4").max()) for s in man["sessions"]
    )
    never = ~np.isfinite(birth)
    print(f"{never.sum()} of {len(ref)} map points are never within {a.radius} m of a trajectory")
    birth[never] = tmax  # shown only at the very end
    order = np.argsort(birth, kind="stable")
    ref[order].astype("<f4").tofile(a.scene / man["reference_map"]["file"])
    birth[order].astype("<f4").tofile(a.scene / "ref_birth.f32")
    man["reference_map"]["birth_file"] = "ref_birth.f32"
    mf.write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
