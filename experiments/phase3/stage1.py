"""Phase 3, stage 1: the 3DGS baseline on NTU4DRadLM cp.  Radar map (ground-truth poses) -> coloured Gaussians -> photometric optimisation; scored against the images (held-out views: PSNR / SSIM)
and against a LiDAR ground-truth map (F-score at 0.3 m, CD, MHD; the Super4DR protocol).  The paper's 3DGS on cp: F-score 0.382, CD 1.104, MHD 0.521; its method: 0.615 / 0.692 / 0.091.

The F-score is computed on the points inside the union of the camera frusta (1-40 m) for BOTH maps, so a map is not penalised for what no camera sees (decision, the paper does not say how the
LiDAR map is cropped).  CD / MHD are our definitions (geometry.fscore_cd_mhd), not necessarily the paper's normalisation; the F-score is the unambiguous number.

usage: python experiments/phase3/stage1.py --repo . --cp outputs/phase3/cp --out outputs/phase3/stage1 [--iters 15000]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from core.map_optimizer.gaussians import C0, GaussianModel, ssim
from core.map_optimizer.geometry import CpRig, fscore_cd_mhd, rasterizer_matrices, undistort_maps


def voxel_down(p: np.ndarray, v: float, score: np.ndarray | None = None) -> np.ndarray:
    """voxel-downsample p (take one representative per voxel of size v).  If `score` is given, keep the point with the highest score in each voxel (used to keep the strongest radar return per voxel)."""
    k = np.floor(p[:, :3] / v).astype(np.int64)
    k -= k.min(0)
    key = (k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]) * (k[:, 2].max() + 1) + k[:, 2]
    if score is None:
        _, idx = np.unique(key, return_index=True)
        return p[idx]
    order = np.argsort(-score, kind="stable")
    _, idx = np.unique(key[order], return_index=True)
    return p[order[idx]]


def radar_map(rig, cp, voxel, rmin=0.0, rmax=1e9):
    """accumulate the radar frames with the ground-truth poses, keeping returns with rmin <= range <= rmax, voxel-downsample keeping the HIGHEST-POWER return per voxel.  -> (xyz [N, 3], power [N] dB)."""
    z = np.load(cp / "radar.npz")
    pts, off, t = z["pts"], z["off"], z["t"]
    out, pw = [], []
    for f in range(len(t)):
        P = rig.world_radar(t[f])
        if P is None:
            continue
        X = pts[off[f] : off[f + 1], :].astype(np.float64)                # [n, 5]: xyz, Doppler, Power
        r = np.linalg.norm(X[:, :3], axis=1)
        X = X[(r >= rmin) & (r <= rmax)]
        out.append(X[:, :3] @ P[:3, :3].T + P[:3, 3])
        pw.append(X[:, 4])
    XYZ = np.concatenate(out)
    PW = np.concatenate(pw)
    k = voxel_down(XYZ, voxel, score=PW)                                  # indices of kept rows (highest power per voxel)
    # recover indices through the same voxel_down logic: the implementation returns rows, not indices; redo with indices
    kk = np.floor(XYZ[:, :3] / voxel).astype(np.int64); kk -= kk.min(0)
    key = (kk[:, 0] * (kk[:, 1].max() + 1) + kk[:, 1]) * (kk[:, 2].max() + 1) + kk[:, 2]
    order = np.argsort(-PW, kind="stable")
    _, idx = np.unique(key[order], return_index=True)
    sel = order[idx]
    return XYZ[sel], PW[sel]


def lidar_map(rig, cp, voxel):
    z = np.load(cp / "lidar_cp.npz")
    t, pts, scan = z["t"], z["pts"], z["scan"]
    out = []
    bounds = np.searchsorted(scan, np.arange(len(t) + 1))              # scans are stored in order: slice, do not mask
    for i in range(len(t)):
        G = rig.G(t[i])
        if G is None:
            continue
        X = pts[bounds[i] : bounds[i + 1]].astype(np.float64)
        out.append(X @ G[:3, :3].T + G[:3, 3])
    return voxel_down(np.concatenate(out), voxel)


def cameras(rig, cp, dev, time_offset=0.0):
    it = np.load(cp / "img_t.npy") + time_offset      # NTU4DRadLM has no camera-radar time synchronisation: the camera clock may be offset from the ground-truth poses
    mapx, mapy = undistort_maps(rig.K, rig.dist, rig.size)
    cams, imgs, ids = [], [], []
    for i, ti in enumerate(it):
        wc = rig.world_cam(ti)
        if wc is None:
            continue
        im = cv2.imread(str(cp / "img" / f"{i:05d}.jpg"))
        im = cv2.remap(im, mapx, mapy, cv2.INTER_LINEAR)[..., ::-1]
        wv, full, ctr, tx, ty = rasterizer_matrices(wc, rig.K, rig.size)
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        cams.append({"K": rig.K, "world_cam": wc, "world_view": T(wv), "full_proj": T(full), "center": T(ctr), "tanx": float(tx), "tany": float(ty), "W": rig.size[0], "H": rig.size[1]})
        imgs.append(torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).to(dev))
        ids.append(i)
    return cams, imgs, ids


def in_frusta(pts, cams, near=1.0, far=40.0, shrink=0.95, dev="cuda"):
    """bool [N]: inside the viewing frustum (near..far m) of at least one camera."""
    P = torch.tensor(pts, dtype=torch.float32, device=dev)
    seen = torch.zeros(len(P), dtype=torch.bool, device=dev)
    for c in cams:
        w2c = torch.tensor(np.linalg.inv(c["world_cam"]), dtype=torch.float32, device=dev)
        q = P @ w2c[:3, :3].T + w2c[:3, 3]
        z = q[:, 2]
        ok = (z > near) & (z < far) & (q[:, 0].abs() < shrink * c["tanx"] * z) & (q[:, 1].abs() < shrink * c["tany"] * z)
        seen |= ok
    return seen.cpu().numpy()


def init_colours(pts, cams, imgs, dev, n_views=120, near=1.0, far=40.0):
    P = torch.tensor(pts, dtype=torch.float32, device=dev)
    acc = torch.zeros(len(P), 3, device=dev)
    cnt = torch.zeros(len(P), 1, device=dev)
    sel = np.linspace(0, len(cams) - 1, n_views).astype(int)
    for i in sel:
        c = cams[i]
        w2c = torch.tensor(np.linalg.inv(c["world_cam"]), dtype=torch.float32, device=dev)
        q = P @ w2c[:3, :3].T + w2c[:3, 3]
        z = q[:, 2]
        K = c["K"]
        u, v = q[:, 0] / z * K[0, 0] + K[0, 2], q[:, 1] / z * K[1, 1] + K[1, 2]
        ok = (z > near) & (z < far) & (u >= 0) & (u < c["W"] - 1) & (v >= 0) & (v < c["H"] - 1)
        col = imgs[i][:, v[ok].long(), u[ok].long()].T.float() / 255.0
        acc[ok] += col
        cnt[ok] += 1
    col = torch.where(cnt > 0, acc / cnt.clamp_min(1), torch.full_like(acc, 0.5))
    return col.cpu().numpy(), float((cnt > 0).float().mean())


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean()))


@torch.no_grad()
def evaluate_images(model, cams, imgs, idx):
    ps, ss = [], []
    for i in idx:
        img, _, _ = model.render(cams[i])
        gt = imgs[i].float() / 255.0
        img = img.clamp(0, 1)
        ps.append(psnr(img, gt))
        ss.append(float(ssim(img, gt)))
    return float(np.mean(ps)), float(np.mean(ss))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--cp", type=Path, default=Path("outputs/phase3/cp"))
    ap.add_argument("--out", type=Path, default=Path("outputs/phase3/stage1"))
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--voxel", type=float, default=0.25, help="radar map voxel (m)")
    ap.add_argument("--keep", type=float, default=0.25, help="fraction of the map points kept for initialisation (paper: 25 %)")
    ap.add_argument("--gt-voxel", type=float, default=0.1)
    ap.add_argument("--time-offset", type=float, default=0.0, help="seconds added to the image timestamps")
    ap.add_argument("--train-stride", type=int, default=1, help="keep every k-th training image (the held-out views stay the same): sensitivity of the map to the spacing of the training views")
    ap.add_argument("--no-densify", action="store_true")
    ap.add_argument("--ground", type=Path, default=None, help="ground_points.npz (stage 2a): depth-assisted ground completion points added to the radar map")
    ap.add_argument("--power-init", action="store_true", help="initialise opacity from radar power (physical prior)")
    ap.add_argument("--support-radius", type=float, default=0.0, help="prune Gaussians farther than this (m) from every seed point (radar + ground), every 500 iterations")
    ap.add_argument("--nbr-prune", action="store_true", help="the paper's neighbourhood-based pruning every 500 iterations")
    ap.add_argument("--interp", action="store_true", help="geometry-aware interpolation densification every 500 iterations from 1000 to iters/2")
    ap.add_argument("--freeze-xyz", action="store_true", help="Gaussian centres are not optimised (isolates what colour / opacity alone say about the radar points)")
    ap.add_argument("--rmin", type=float, default=0.0)
    ap.add_argument("--rmax", type=float, default=1e9)
    ap.add_argument("--no-lidar", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rig = CpRig(a.repo)
    res = {"iters": a.iters}
    t0 = time.time()

    pts, power = radar_map(rig, a.cp, a.voxel, a.rmin, a.rmax)
    if a.keep < 1:
        k = rng.random(len(pts)) < a.keep
        pts, power = pts[k], power[k]
    print(f"radar map: {len(pts)} points after voxel {a.voxel} m and keeping {a.keep:.0%}, power median {np.median(power):.1f} dB, p90 {np.percentile(power, 90):.1f} dB ({time.time() - t0:.0f}s)", flush=True)
    ground_rgb = None
    n_radar = len(pts)
    if a.ground is not None:
        g = np.load(a.ground)
        pts = np.concatenate([pts, g["xyz"].astype(np.float64)])
        # ground points carry a nominal "high" power = radar's p75 (they are confident, from aligned planes)
        g_power = np.full(len(g["xyz"]), np.percentile(power, 75), dtype=np.float32)
        power = np.concatenate([power, g_power])
        ground_rgb = g["rgb"]
        res["ground_points"] = len(g["xyz"])
        print(f"+ {len(g['xyz'])} ground-completion points -> {len(pts)} map points", flush=True)
    cams, imgs, ids = cameras(rig, a.cp, dev, a.time_offset)
    n = len(cams)
    test = np.arange(n)[::8]
    train = np.setdiff1d(np.arange(n), test)
    train = train[:: a.train_stride]
    print(f"cameras {n} (train {len(train)}, test {len(test)}), images undistorted ({time.time() - t0:.0f}s)", flush=True)
    res.update(radar_points=len(pts), cameras=n)

    gt = crop = None
    if not a.no_lidar:
        gt = lidar_map(rig, a.cp, a.gt_voxel)
        gmask = in_frusta(gt, [cams[i] for i in range(0, n, 5)])
        gt_c = gt[gmask]
        pm = in_frusta(pts, [cams[i] for i in range(0, n, 5)])
        m0 = fscore_cd_mhd(pts[pm], gt_c)
        res["raw_radar_map"] = m0
        res["lidar_points"], res["lidar_points_in_view"] = len(gt), len(gt_c)
        print(f"LiDAR GT: {len(gt)} points, {len(gt_c)} in view; raw radar map in view ({pm.sum()} pts): F {m0['fscore']:.3f} (P {m0['precision']:.3f} R {m0['recall']:.3f}) CD {m0['cd']:.3f} MHD {m0['mhd']:.3f}", flush=True)

    col, seen = init_colours(pts, cams, imgs, dev)
    if ground_rgb is not None:
        col[-len(ground_rgb):] = ground_rgb                           # ground points carry the colour of their own pixel
    print(f"colour init: {100 * seen:.0f}% of points seen by a sampled camera", flush=True)
    cc = np.array([c["world_cam"][:3, 3] for c in cams])
    extent = float(1.1 * np.linalg.norm(cc - cc.mean(0), axis=1).max())
    # power -> initial opacity: map [p10, p90] of power to opacity [0.05, 0.6] (monotonic, bounded).  High-SNR radar returns start more opaque, so the gradient has less reason to move them.
    p10, p90 = float(np.percentile(power, 10)), float(np.percentile(power, 90))
    op0 = 0.05 + 0.55 * np.clip((power - p10) / max(p90 - p10, 1e-6), 0, 1).astype(np.float32) if a.power_init else None
    if op0 is not None:
        print(f"power-driven opacity init: 0.05 (p10 {p10:.1f} dB) -> 0.60 (p90 {p90:.1f} dB), median {float(np.median(op0)):.2f}", flush=True)
    model = GaussianModel(pts, col, extent, dev, init_opacity=op0)
    print(f"scene extent {extent:.1f} m, {len(model.xyz)} Gaussians", flush=True)

    support_tree = None
    if a.support_radius > 0:
        from scipy.spatial import cKDTree

        support_tree = cKDTree(pts)
    dens_end = 0 if a.no_densify else a.iters // 2
    if a.freeze_xyz:
        model.xyz_lr0 = model.xyz_lr1 = 0.0
    for it in range(1, a.iters + 1):
        model.update_lr(it, a.iters)
        i = int(rng.choice(train))
        img, radii, screen = model.render(cams[i])
        g = imgs[i].float() / 255.0
        loss = 0.8 * (img - g).abs().mean() + 0.2 * (1.0 - ssim(img, g))
        loss.backward()
        with torch.no_grad():
            vis = radii > 0
            model.max_radii[vis] = torch.maximum(model.max_radii[vis], radii[vis].float())
            if it < dens_end:
                model.accumulate(screen.grad, vis)
            model.opt.step()
            model.opt.zero_grad(set_to_none=True)
            if 500 <= it < dens_end and it % 100 == 0:
                model.densify_and_prune()
            if it < dens_end and it % 3000 == 0:
                model.reset_opacity()
            if a.interp and 1000 <= it < a.iters // 2 and it % 500 == 0:
                model.interpolate()
            if it >= 500 and it % 500 == 0 and it <= int(0.9 * a.iters):
                if support_tree is not None:
                    model.prune_unsupported(support_tree, a.support_radius)
                if a.nbr_prune:
                    model.prune_isolated()
        if it % 500 == 0 or it == a.iters:
            print(f"it {it}: loss {float(loss):.4f}, Gaussians {len(model.xyz)}, {time.time() - t0:.0f}s", flush=True)

    p, s = evaluate_images(model, cams, imgs, test)
    res["psnr"], res["ssim"] = p, s
    res["gaussians"] = len(model.xyz)
    print(f"held-out views ({len(test)}): PSNR {p:.2f}, SSIM {s:.3f}", flush=True)
    if gt is not None:
        cen = model.centres()
        cm = in_frusta(cen, [cams[i] for i in range(0, n, 5)])
        m1 = fscore_cd_mhd(cen[cm], gt_c)
        res["optimised_map"] = m1
        allc = model.xyz.detach().cpu().numpy()
        am = in_frusta(allc, [cams[i] for i in range(0, n, 5)])
        m2 = fscore_cd_mhd(allc[am], gt_c)
        res["optimised_map_all_gaussians"] = m2
        opa = torch.sigmoid(model.opacity).squeeze().detach().cpu().numpy()
        res["by_opacity"] = {}
        for th in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4):
            k = (opa > th) & am
            if k.sum() > 100:
                mm = fscore_cd_mhd(allc[k], gt_c)
                res["by_opacity"][str(th)] = {**mm, "n": int(k.sum())}
                print(f"  opacity > {th:.2f}: {int(k.sum()):7d} Gaussians  F {mm['fscore']:.3f} (P {mm['precision']:.3f} R {mm['recall']:.3f})", flush=True)
        print(f"all Gaussian centres in view ({am.sum()} of {len(allc)}): F {m2['fscore']:.3f} (P {m2['precision']:.3f} R {m2['recall']:.3f}) CD {m2['cd']:.3f} MHD {m2['mhd']:.3f}", flush=True)
        print(f"optimised Gaussian centres in view ({cm.sum()} of {len(cen)}): F {m1['fscore']:.3f} (P {m1['precision']:.3f} R {m1['recall']:.3f}) CD {m1['cd']:.3f} MHD {m1['mhd']:.3f}", flush=True)
    (a.out / "result.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(a.out / "gaussians.npz", xyz=model.xyz.detach().cpu().numpy(), f_dc=model.f_dc.detach().cpu().numpy(), opacity=model.opacity.detach().cpu().numpy(), scaling=model.scaling.detach().cpu().numpy())
    print("done", flush=True)


if __name__ == "__main__":
    main()
