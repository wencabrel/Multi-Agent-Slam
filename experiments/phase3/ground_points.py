"""Phase 3 stage 2a: depth-assisted ground completion for the whole cp sequence (Super4DR Sec. IV-B1, core/map_optimizer/growth.py).

For every STEP-th image: road mask x metric depth (focal scale + radar-anchored per-frame scale) -> world points; their plane is aligned to the ground plane of the radar points on the road
(rotation + shift along the normal, bounded); points up to MAX_DEPTH m kept, with the RGB of their pixel.  Voxel-downsampled union -> outputs/phase3/cp/ground_points.npz (xyz, rgb).

usage: python experiments/phase3/ground_points.py --repo . --cp outputs/phase3/cp [--step 5] [--max-depth 12]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from adapters.depth_prior import ImagePriors, anchor_scale
from core.map_optimizer.geometry import CpRig
from core.map_optimizer.growth import align_ground, fit_plane_ransac


def voxel_down(p, v):
    k = np.floor(p[:, :3] / v).astype(np.int64)
    k -= k.min(0)
    key = (k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]) * (k[:, 2].max() + 1) + k[:, 2]
    return np.unique(key, return_index=True)[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--cp", type=Path, default=Path("outputs/phase3/cp"))
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--max-depth", type=float, default=12.0)
    ap.add_argument("--pixel-stride", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.25)
    ap.add_argument("--est-poses", type=Path, default=None, help="npz (t, T) of ESTIMATED world <- radar poses (Phase 4): every pose comes from the odometry instead of the reference")
    ap.add_argument("--out-name", default="ground_points.npz")
    a = ap.parse_args()
    rig = CpRig(a.repo)
    if a.est_poses is not None:
        from core.map_optimizer.geometry import EstimatedRig

        e = np.load(a.est_poses)
        rig = EstimatedRig(a.repo, e["t"], e["T"])
    z = np.load(a.cp / "radar.npz")
    pts, off, t = z["pts"], z["off"], z["t"]
    it = np.load(a.cp / "img_t.npy")
    pr = ImagePriors(focal_px=rig.K[0, 0])
    Rc, Tc = rig.C[:3, :3], rig.C[:3, 3]
    W_all, C_all, used, skipped = [], [], 0, 0
    for i in range(0, len(it), a.step):
        wc = rig.world_cam(it[i])
        if wc is None:
            continue
        im = Image.open(a.cp / "img" / f"{i:05d}.jpg").convert("RGB")
        P = pr(im)
        f = int(np.argmin(abs(t - it[i])))
        X = np.concatenate([pts[off[g] : off[g + 1], :3] for g in range(max(f - 2, 0), min(f + 3, len(t)))]).astype(float)
        pc = X @ Rc.T + Tc
        m = pc[:, 2] > 3
        uv, _ = cv2.projectPoints(pc[m], np.zeros(3), np.zeros(3), rig.K, rig.dist)
        uv = uv[:, 0]
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < 639) & (uv[:, 1] >= 0) & (uv[:, 1] < 479)
        uvi = uv[ok].astype(int)
        depth = P.depth * anchor_scale(P.depth, P.valid, uvi, pc[m][ok, 2])
        Gf = rig.world_radar(t[f])
        Xw = X[m][ok] @ Gf[:3, :3].T + Gf[:3, 3]
        pr_ = fit_plane_ransac(Xw[P.road[uvi[:, 1], uvi[:, 0]] & (pc[m][ok, 2] < 30)])
        vs, us = np.mgrid[0 : 480 : a.pixel_stride, 0 : 640 : a.pixel_stride]
        vs, us = vs.ravel(), us.ravel()
        sel = P.road[vs, us] & P.valid[vs, us] & (depth[vs, us] < 30)
        u, v = us[sel], vs[sel]
        d = depth[v, u]
        ray = cv2.undistortPoints(np.stack([u, v], 1).astype(np.float64)[:, None], rig.K, rig.dist)[:, 0]
        Wv = np.concatenate([ray * d[:, None], d[:, None]], 1) @ wc[:3, :3].T + wc[:3, 3]
        pv = fit_plane_ransac(Wv)
        if pr_ is None or pv is None:
            skipped += 1
            continue
        Wa, (tilt, shift) = align_ground(Wv, pv, pr_)
        if shift == 0.0:                         # alignment rejected (out of bounds): the unaligned near-field ground is biased, do not use this frame
            skipped += 1
            continue
        keep = d < a.max_depth
        W_all.append(Wa[keep])
        C_all.append(np.array(im)[v[keep], u[keep]] / 255.0)
        used += 1
    W, C = np.concatenate(W_all), np.concatenate(C_all)
    k = voxel_down(W, a.voxel)
    np.savez(a.cp / a.out_name, xyz=W[k].astype(np.float32), rgb=C[k].astype(np.float32))
    print(f"frames used {used}, skipped {skipped}; ground points {len(W)} -> {len(k)} after voxel {a.voxel} m", flush=True)


if __name__ == "__main__":
    main()
