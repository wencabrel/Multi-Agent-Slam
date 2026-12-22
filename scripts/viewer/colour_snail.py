"""Colour the radar points of the SNAIL-Radar scene from the ZED2i left camera.

The SNAIL bags carry the camera only as grayscale (image_raw_gray), so the colour of a point is the brightness the camera
recorded at its pixel: grey, not hue. The camera frames must already be extracted into outputs/viewer/<scene>/session_<i>
(scripts/viewer/extract_camera.py with the image_raw_gray topic). The per-frame point sampling repeats build_multi.py
exactly (same seed, same frame step, same height band), so the colours line up with the points already exported;
the script checks the point count against pts_own.f32 of every session.

usage: PYTHONPATH=. python scripts/viewer/colour_snail.py --repo . --scene outputs/viewer/snail_RSD --frame-step 3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

BAND = (-1.5, 4.0)  # display band, as in build_multi.py


def _load(path: Path, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--per-frame", type=int, default=60)
    a = ap.parse_args()
    repo = a.repo.resolve()
    single = _load(Path(__file__).resolve().parent / "build_single.py", "build_single")
    mp = a.scene / "manifest.json"
    man = json.loads(mp.read_text())
    rng = np.random.default_rng(7)  # one generator across the sessions, as in build_multi.py
    for i, s in enumerate(man["sessions"]):
        sd = a.scene / s["dir"]
        z = np.load(
            repo / f"outputs/p5_snail/cache/snail_{s['name'].removeprefix('snail_')}_oculii_ro.npz",
            allow_pickle=True,
        )
        t_all, off, pts_all = z["t"], z["offsets"], z["pts"]
        keep = np.arange(0, len(t_all), a.frame_step)
        t0 = float(t_all[0])
        colour = single.make_colourer(repo, sd, t0, t0, rig="snail")
        cols = []
        for f in keep:
            Q = pts_all[off[f] : off[f + 1], :3]
            Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
            if len(Q) > a.per_frame:
                Q = Q[rng.choice(len(Q), a.per_frame, replace=False)]
            if not len(Q):
                continue
            cols.append(colour(Q, float(t_all[f]) - t0))
        C = np.concatenate(cols)
        n_pts = (sd / "pts_own.f32").stat().st_size // 12
        if len(C) != n_pts:
            raise SystemExit(f"{s['name']}: {len(C)} colours but {n_pts} points: wrong frame step?")
        C.tofile(sd / "pts_rgb.u8")
        s["rgb_file"] = "pts_rgb.u8"
        print(f"{s['name']}: {len(C)} points, {float((C[:, 3] > 0).mean()):.2f} seen by the camera")
    man.pop("no_camera", None)
    man["camera_gray"] = True
    man["sensor_note"] = (
        "radar only: no LiDAR points in these sessions; the camera is grayscale, so point colours are camera brightness"
    )
    mp.write_text(json.dumps(man))


if __name__ == "__main__":
    main()
