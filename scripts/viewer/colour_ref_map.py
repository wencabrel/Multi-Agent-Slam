"""Give the LiDAR reference map of an NTU4DRadLM-based scene the colours of the RGB camera.

Every map point is projected into every camera image taken within range of it, with the
calibration shipped with the dataset (calib_livox_to_rgb, calib_cam_rgb) and the reference
LiDAR poses. A point takes the pixel colour of the nearest image that really sees it: a
depth buffer built from the map itself rejects points hidden behind a nearer surface.
Points no image sees keep a zero alpha, and the viewer draws them with the height colours.
The camera only colours the display; no method reads it.

usage: python scripts/viewer/colour_ref_map.py --repo . --seq ntu_cp --scene outputs/viewer/ntu_cp \
           --images outputs/phase3/cp/img --image-times outputs/phase3/cp/img_t.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp


def kv(path):
    return {
        ln.split(":")[0].strip(): np.array(ln.split(":", 1)[1].split(), float)
        for ln in Path(path).read_text().splitlines()
        if ":" in ln and not ln.startswith("#")
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--image-times", type=Path, required=True)
    ap.add_argument("--max-range", type=float, default=35.0)
    ap.add_argument("--image-step", type=int, default=1)
    ap.add_argument("--debug-image", type=Path, default=None)
    a = ap.parse_args()
    repo = a.repo.resolve()
    man = json.loads((a.scene / "manifest.json").read_text())
    ref = np.fromfile(a.scene / man["reference_map"]["file"], "<f4").reshape(-1, 3)
    cal = repo / "data/ntu4dradlm/calib"
    v = kv(cal / "calib_livox_to_rgb.txt")
    Rc, tc = v["R"].reshape(3, 3), v["T"]
    c = kv(cal / "calib_cam_rgb.txt")
    K, dist = c["K_00"].reshape(3, 3), c["D_00"][:5]
    W, H = (int(x) for x in c["S_00"])
    z = np.load(repo / f"outputs/phase65/ref_{a.seq}.npz")
    pt, pT = z["t"], z["T"]
    slerp = Slerp(pt, Rotation.from_matrix(pT[:, :3, :3]))
    img_t = np.load(a.image_times)
    names = sorted(a.images.glob("*.jpg"))
    assert len(names) == len(img_t), (len(names), len(img_t))
    tree = cKDTree(ref[:, :2])
    best = np.full(len(ref), np.inf, np.float32)
    rgb = np.zeros((len(ref), 4), np.uint8)
    for k in range(0, len(names), a.image_step):
        t = img_t[k]
        if t < pt[0] or t > pt[-1]:
            continue
        R = slerp([t]).as_matrix()[0]
        p = np.array([np.interp(t, pt, pT[:, i, 3]) for i in range(3)])
        cand = np.array(tree.query_ball_point(p[:2], a.max_range))
        if len(cand) < 50:
            continue
        pc = (ref[cand].astype(np.float64) - p) @ R @ Rc.T + tc  # cam <- livox <- world
        front = pc[:, 2] > 0.5
        cand, pc = cand[front], pc[front]
        uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, dist)
        uv = uv[:, 0]
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        cand, pc, uv = cand[ok], pc[ok], uv[ok]
        if not len(cand):
            continue
        ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        zb = np.full((H, W), np.inf, np.float32)
        np.minimum.at(zb, (vi, ui), pc[:, 2].astype(np.float32))
        zb = cv2.erode(
            zb, np.ones((7, 7), np.uint8)
        )  # a surface hides what lies behind its neighbours
        seen = pc[:, 2] <= zb[vi, ui] + 0.5
        img = cv2.imread(str(names[k]))
        col = img[vi, ui][:, ::-1]
        take = seen & (pc[:, 2] < best[cand])
        best[cand[take]] = pc[take, 2]
        rgb[cand[take], :3] = col[take]
        rgb[cand[take], 3] = 255
        if a.debug_image is not None and k == len(names) // 2:
            dbg = img.copy()
            for (u, w_), cc in zip(uv[seen][::3], col[seen][::3]):
                cv2.circle(dbg, (int(u), int(w_)), 1, (0, 255, 0), -1)
            cv2.imwrite(str(a.debug_image), dbg)
    rgb.tofile(a.scene / "ref_rgb.u8")
    man["reference_map"]["rgb_file"] = "ref_rgb.u8"
    man["reference_map"]["rgb_source"] = "RGB camera images projected with the dataset calibration"
    (a.scene / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"{int((rgb[:, 3] > 0).sum())} of {len(ref)} map points coloured")


if __name__ == "__main__":
    main()
