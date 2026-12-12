"""Give the LiDAR reference map of an NTU4DRadLM-based scene the colours of the RGB camera.

Every map point is projected into every camera image taken within range of it, with the
calibration shipped with the dataset (calib_livox_to_rgb, calib_cam_rgb) and the reference
LiDAR poses. A point takes the pixel colour of the nearest image that really sees it: a
depth buffer built from the map itself rejects points hidden behind a nearer surface.
Points no image sees keep a zero alpha, and the viewer draws them with the height colours.
The camera only colours the display; no method reads it.

Super4DR scenes (--rig super4dr) use the camera stream already extracted for the viewer (session_day/cam_color.bin) and
the motion-based calibration of build_single.py.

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
    ap.add_argument("--rig", choices=["ntu", "super4dr"], default="ntu")
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--image-times", type=Path, default=None)
    ap.add_argument("--max-range", type=float, default=35.0)
    ap.add_argument("--image-step", type=int, default=1)
    ap.add_argument(
        "--fade-from",
        type=float,
        default=0.0,
        help="metres: beyond this range a measured colour fades toward its grey over the next 30 m "
        "(haze and the calibration error make distant colours unreliable); 0 = off",
    )
    ap.add_argument("--debug-image", type=Path, default=None)
    a = ap.parse_args()
    repo = a.repo.resolve()
    man = json.loads((a.scene / "manifest.json").read_text())
    ref = np.fromfile(a.scene / man["reference_map"]["file"], "<f4").reshape(-1, 3)
    z = np.load(repo / f"outputs/phase65/ref_{a.seq}.npz")
    pt, pT = z["t"], z["T"]
    slerp = Slerp(pt, Rotation.from_matrix(pT[:, :3, :3]))
    if a.rig == "super4dr":
        import importlib.util

        from core.pipeline.datasets.super4dr import R_CANONICAL_FROM_CAR as R_CAN

        sp = importlib.util.spec_from_file_location(
            "build_single", Path(__file__).resolve().parent / "build_single.py"
        )
        bsingle = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(bsingle)
        # raw LiDAR frame -> camera: canonical-to-camera rotation after the raw-to-canonical one
        Rc, tc = np.array(bsingle.SUPER4DR_CAM_R) @ R_CAN, np.zeros(3)
        f0 = bsingle.SUPER4DR_CAM_F
        sd = a.scene / "session_day"
        idx = json.loads((sd / "cam_index.json").read_text())["streams"]["color"]
        buf = (sd / "cam_color.bin").read_bytes()
        t0 = float(np.load(repo / f"data/super4dr_bag/{a.seq}/radar.npz")["stamp"][0])
        img_t = np.array(idx["t"]) + t0

        def load_image(k):
            return cv2.imdecode(
                np.frombuffer(buf[idx["off"][k] : idx["off"][k] + idx["len"][k]], np.uint8), 1
            )

        n_img = len(img_t)
        H, W = load_image(0).shape[:2]
        K, dist = np.array([[f0, 0, 320], [0, f0, 240], [0, 0, 1.0]]), np.zeros(5)
        K[:2] *= W / 640.0
        K[2, 2] = 1.0
    else:
        cal = repo / "data/ntu4dradlm/calib"
        v = kv(cal / "calib_livox_to_rgb.txt")
        # the stored LiDAR points X' are in the frame of convert_ntu_lidar.py: radar-canonical Xc = R_CAN X' and the raw Livox point is
        # p_l = Rlr Xc + Tlr (calib_radar_to_livox), so camera <- Livox <- canonical <- stored
        R_CAN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        rl = kv(cal / "calib_radar_to_livox.txt")
        Rlr, Tlr = rl["R"].reshape(3, 3), rl["T"]
        Rl2c, tl2c = v["R"].reshape(3, 3), v["T"]
        Rc, tc = Rl2c @ Rlr @ R_CAN, Rl2c @ Tlr + tl2c
        c = kv(cal / "calib_cam_rgb.txt")
        K, dist = c["K_00"].reshape(3, 3), c["D_00"][:5]
        W, H = (int(x) for x in c["S_00"])
        if (
            a.images is None
        ):  # the camera stream already extracted for the viewer (session_day/cam_color.bin)
            sd = a.scene / "session_day"
            idx = json.loads((sd / "cam_index.json").read_text())["streams"]["color"]
            buf = (sd / "cam_color.bin").read_bytes()
            t0 = float(np.load(repo / f"data/super4dr_bag/{a.seq}/radar.npz")["stamp"][0])
            img_t = np.array(idx["t"]) + t0
            n_img = len(img_t)

            def load_image(k):
                im = cv2.imdecode(
                    np.frombuffer(buf[idx["off"][k] : idx["off"][k] + idx["len"][k]], np.uint8), 1
                )
                return cv2.resize(im, (W, H)) if im.shape[1] != W else im

        else:
            img_t = np.load(a.image_times)
            names = sorted(a.images.glob("*.jpg"))
            assert len(names) == len(img_t), (len(names), len(img_t))
            n_img = len(names)

            def load_image(k):
                return cv2.imread(str(names[k]))

    tree = cKDTree(ref[:, :2])
    best = np.full(len(ref), np.inf, np.float32)
    rgb = np.zeros((len(ref), 4), np.uint8)
    for k in range(0, n_img, a.image_step):
        t = img_t[k]
        if t < pt[0] or t > pt[-1]:
            continue
        R = slerp([t]).as_matrix()[0]
        p = np.array([np.interp(t, pt, pT[:, i, 3]) for i in range(3)])
        if man["reference_map"].get("z_flattened"):
            p[2] = np.median(
                pT[:, 2, 3]
            )  # the map was lifted to the median pose height (build_single.py)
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
        img = load_image(k)
        col = img[vi, ui][:, ::-1]
        if a.fade_from > 0:
            keep = np.clip(1.0 - (pc[:, 2] - a.fade_from) / 30.0, 0.35, 1.0)[:, None]
            lum = col.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
            col = np.clip(lum[:, None] + (col - lum[:, None]) * keep, 0, 255).astype(np.uint8)
        take = seen & (pc[:, 2] < best[cand])
        best[cand[take]] = pc[take, 2]
        rgb[cand[take], :3] = col[take]
        rgb[cand[take], 3] = 255
        if a.debug_image is not None and k == n_img // 2:
            dbg = img.copy()
            for (u, w_), cc in zip(uv[seen][::3], col[seen][::3]):
                cv2.circle(dbg, (int(u), int(w_)), 1, (0, 255, 0), -1)
            cv2.imwrite(str(a.debug_image), dbg)
    rgb.tofile(a.scene / "ref_rgb.u8")
    man["reference_map"]["rgb_file"] = "ref_rgb.u8"
    man["reference_map"]["rgb_source"] = "RGB camera images projected with " + (
        "the dataset calibration" if a.rig == "ntu" else "the motion-based Super4DR calibration"
    )
    (a.scene / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"{int((rgb[:, 3] > 0).sum())} of {len(ref)} map points coloured")


if __name__ == "__main__":
    main()
