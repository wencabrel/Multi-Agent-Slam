"""Phase 3 multi-session, own algorithm: Dense Visual Seeds (DVS).

For every training image, back-project every valid-depth pixel into 3D with the camera pose and a radar-anchored metric depth, carrying its RGB and semantic class.  Add the radar returns of the
region as high-confidence seeds.  Voxelise -> initialise Gaussians (opacity and scale from the class, centres fixed or on a tiny learning rate).  Train with a photometric loss on colour and opacity
only; no gradient-driven densification.

Condition "naive" vs "fused" uses the same images but different session poses (consensus rigid placement vs our Phase 6 fused drift field + vertical).  "single-<s>" uses only session s.
Held-out = all images of `--holdout <session>`; a trivial baseline (mean training image) is reported alongside.

usage: PYTHONPATH=. python experiments/phase3/ms_dvs.py --conditions naive fused [--iters 8000] [--holdout loop2] [--save-renders DIR]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ms_common as mc  # noqa: E402

from adapters.depth_prior import ImagePriors, anchor_scale  # noqa: E402
from core.map_optimizer.dense_seeds import build as build_seeds, seeds_from_image, seeds_from_radar  # noqa: E402
from core.map_optimizer.gaussians import GaussianModel, ssim  # noqa: E402
from core.map_optimizer.geometry import CpRig, rasterizer_matrices, undistort_maps  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

VOXEL = 0.15
MAX_DEPTH = 25.0
SCALE_K = 1.0
OP_OTHER = 0.7
SEED_MODE = "dense"                                          # radar: radar seeds only (standard baseline); dense: every valid pixel; hybrid: radar + ground (<= 12 m) + sky + far field (>= 20 m), near coverage from training
HOOD = None                                                   # [480, 640] bool: the car bonnet (static in all loop images): no seeds, no loss, no scoring
DENSIFY = False
XYZ_LR = 0.0     # relative to the 3DGS default (1.0); set by --xyz-lr                                                # centres FROZEN: depth and radar set geometry; photometric loss refines only colour / opacity / scale / rotation


def radar_pose_fn(R, p, t):
    sl = Slerp(t, Rotation.from_matrix(R))

    def at(x):
        x = float(np.clip(x, t[0], t[-1]))
        T = np.eye(4)
        T[:3, :3] = sl([x]).as_matrix()[0]
        T[:3, 3] = [np.interp(x, t, p[:, k]) for k in range(3)]
        return T

    return at


def cache_priors(ms, pr):
    """per image: a small dict {depth, valid, sky, road, building} on CPU (uint8 masks)."""
    """per image: depth, valid, sky, road, building (all masks); anchored scale applied if radar ground-truth not yet known."""
    out = {}
    for n in mc.NAMES:
        it = np.load(ms / n / "img_t.npy")
        items = []
        for i in range(len(it)):
            im = Image.open(ms / n / "img" / f"{i:05d}.jpg").convert("RGB")
            P = pr(im)
            items.append({"depth": P.depth.astype(np.float32), "valid": P.valid, "sky": P.sky, "road": P.road, "building": P.building})
        out[n] = items
        print(f"  priors {n}: {len(items)} images", flush=True)
    return out


def anchor_depth_with_radar(prior, K, dist, Rc, Tc, pts_frame, max_range=25.0):
    """radar points of this frame (in the radar frame) project to the image; use them to fit a global scalar correction to the depth."""
    pc = pts_frame @ Rc.T + Tc
    m = pc[:, 2] > 3
    uv, _ = cv2.projectPoints(pc[m], np.zeros(3), np.zeros(3), K, dist)
    uv = uv[:, 0]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < 639) & (uv[:, 1] >= 0) & (uv[:, 1] < 479)
    uvi = uv[ok].astype(int)
    return float(anchor_scale(prior.depth, prior.valid, uvi, pc[m][ok, 2], max_range=max_range))


def build_condition_seeds(cond, repo, rig, caches, Z, regions, pc, holdout=None):
    """build seeds, cameras and images for a condition.  Held-out session contributes CAMERAS (for scoring) but no seeds."""
    sessions = [cond.split("-", 1)[1]] if cond.startswith(("single-", "gt-")) else list(mc.NAMES)
    mapx, mapy = undistort_maps(rig.K, rig.dist, rig.size)
    Rc, Tc = rig.C[:3, :3], rig.C[:3, 3]
    xyz_all, rgb_all, cls_all, fp_all = [], [], [], []
    cams, imgs, sess = [], [], []
    for n in sessions:
        tk, P0 = Z[f"t_{n}"], Z[f"P0_{n}"]
        c = caches[n]
        if cond == "naive":
            R_, p_ = mc.frame_poses(c, tk, P0, Z[f"PB_{n}"], None)
        elif cond == "fused":
            R_, p_ = mc.frame_poses(c, tk, P0, Z[f"F_{n}"], Z[f"C_{n}"])
        elif cond.startswith("gt-"):                              # ground-truth poses (gt_odom) of this session at the radar frame times (frames outside the ground truth keep the odometry pose)
            grig = CpRig(repo, n)
            R_, p_ = c["R"].astype(float).copy(), c["p"].astype(float).copy()
            for f_, tt in enumerate(c["t"]):
                W_ = grig.world_radar(tt)
                if W_ is not None:
                    R_[f_], p_[f_] = W_[:3, :3], W_[:3, 3]
        else:
            R_, p_ = c["R"].astype(float), c["p"].astype(float)
        at = radar_pose_fn(R_, p_, c["t"])
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{n}_oculii_ro.npz", allow_pickle=True)
        pts_all, off = z["pts"], z["offsets"]
        # radar seeds (every frame of the region, 3-30 m)
        use_seeds = holdout is None or n != holdout
        if use_seeds:
            rx = []
            for f in regions[n]["frames"]:
                X = pts_all[off[f] : off[f + 1]].astype(float)
                r = np.linalg.norm(X[:, :3], axis=1)
                X = X[(r >= 3) & (r <= 30)]
                rx.append(X[:, :3] @ R_[f].T + p_[f])
            rx = np.concatenate(rx)
            xr, cr, clr, fpr = seeds_from_radar(rx)
            xyz_all.append(xr)
            rgb_all.append(cr)
            cls_all.append(clr)
            fp_all.append(fpr)
        # cameras for every image; dense seeds only if `use_seeds`
        it = np.load(f"outputs/phase3/ms/{n}/img_t.npy")
        for i, ti in enumerate(it):
            wc = at(ti) @ np.linalg.inv(rig.C)
            im = cv2.imread(f"outputs/phase3/ms/{n}/img/{i:05d}.jpg")
            im = cv2.remap(im, mapx, mapy, cv2.INTER_LINEAR)
            wv, full, ctr, tx, ty = rasterizer_matrices(wc, rig.K, rig.size)
            T = lambda a: torch.tensor(a, dtype=torch.float32, device="cuda")
            cams.append({"world_cam": wc, "world_view": T(wv), "full_proj": T(full), "center": T(ctr), "tanx": float(tx), "tany": float(ty), "W": rig.size[0], "H": rig.size[1]})
            imgs.append(torch.from_numpy(np.ascontiguousarray(im[..., ::-1])).permute(2, 0, 1).cuda())
            sess.append(n)
            if not use_seeds:
                continue
            # anchor the depth against this image's nearest radar frame (frame index at image time)
            f = int(np.argmin(abs(c["t"] - ti)))
            gs = np.arange(max(f - 2, 0), min(f + 3, len(c["t"])))
            Xf = np.concatenate([pts_all[off[g] : off[g + 1], :3] for g in gs]).astype(float)
            class _P0: pass
            p0 = _P0()
            p0.depth, p0.valid = pc[n][i]["depth"], pc[n][i]["valid"]
            s = anchor_depth_with_radar(p0, rig.K, rig.dist, Rc, Tc, Xf)
            scaled = pc[n][i]
            # cheaper than copying: adjust depth array in place is risky (shared); do a local shallow copy
            local = type(scaled)(**{k: getattr(scaled, k) for k in ("depth", "valid", "sky", "road", "building")}) if False else scaled
            class _Pri: pass
            lp = _Pri()
            lp.depth = scaled["depth"] * s
            lp.valid, lp.sky, lp.road, lp.building = scaled["valid"], scaled["sky"], scaled["road"], scaled["building"]
            if HOOD is not None:
                lp.reject = HOOD
            xi, ci, cli, fpi = seeds_from_image(lp, wc, rig.K, rig.dist, im, max_depth=MAX_DEPTH)
            if SEED_MODE == "radar":                                                    # standard-method baseline: radar seeds only (cameras and images are still used for training)
                xi, ci, cli, fpi = xi[:0], ci[:0], cli[:0], fpi[:0]
            if SEED_MODE == "hybrid":
                dseed = fpi * rig.K[0, 0] / 4.0                                      # seed depth from its footprint (stride 4)
                kh = (cli == 4) | (dseed >= 20.0) | ((cli == 1) & (dseed <= 12.0))
                xi, ci, cli, fpi = xi[kh], ci[kh], cli[kh], fpi[kh]
            xyz_all.append(xi)
            rgb_all.append(ci)
            cls_all.append(cli)
            fp_all.append(fpi)
    xyz = np.concatenate(xyz_all)
    rgb = np.concatenate(rgb_all)
    cls = np.concatenate(cls_all)
    fp = np.concatenate(fp_all)
    seeds = build_seeds(xyz, rgb, cls, fp, voxel=VOXEL, scale_k=SCALE_K, op_img=OP_OTHER)
    return seeds, cams, imgs, np.array(sess)


def psnr(a, b):
    if HOOD is not None:
        m = torch.tensor(~HOOD, device=a.device)
        return float(-10 * torch.log10((((a - b) ** 2).mean(0))[m].mean()))
    return float(-10 * torch.log10(((a - b) ** 2).mean()))


def ssim_m(a, b):
    if HOOD is not None:
        k = torch.tensor(~HOOD, device=a.device).float()[None]
        a = a * k + b * (1 - k)
    return float(ssim(a, b))


def train_and_score(cond, seeds, cams, imgs, sess, iters, log, holdout=None, save_dir=None):
    n = len(cams)
    held = np.zeros(n, bool)
    if holdout is not None:
        held[sess == holdout] = True
    else:
        for s in np.unique(sess):
            ii = np.nonzero(sess == s)[0]
            held[ii[::8]] = True
    train = np.nonzero(~held)[0]
    cc = np.array([c["world_cam"][:3, 3] for c in cams])
    extent = float(1.1 * np.linalg.norm(cc - cc.mean(0), axis=1).max())
    model = GaussianModel(seeds.xyz.astype(np.float64), seeds.rgb, extent, "cuda", init_opacity=seeds.opacity0)
    # class-specific initial scale
    with torch.no_grad():
        model.scaling[:] = torch.log(torch.tensor(seeds.scale0, dtype=torch.float32, device="cuda"))[:, None].repeat(1, 3)
    model.xyz_lr0, model.xyz_lr1 = model.xyz_lr0 * XYZ_LR, model.xyz_lr1 * XYZ_LR     # centres: 0 = frozen, 1 = the 3DGS default schedule
    if not DENSIFY:
        model.resplit_M = 0                                 # no densification: no resplit
    log(f"[{cond}] seeds {len(seeds.xyz)} (radar {int((seeds.cls == 3).sum())}, building {int((seeds.cls == 2).sum())}, road {int((seeds.cls == 1).sum())}, other {int((seeds.cls == 0).sum())}, sky {int((seeds.cls == 4).sum())}), extent {extent:.0f} m, images {n} (train {len(train)}, held-out {int(held.sum())})")
    hood_t = torch.tensor(HOOD, device="cuda") if HOOD is not None else None
    keep_t = (~hood_t).float()[None] if hood_t is not None else None
    t0 = time.time()
    rng = np.random.default_rng(0)
    for it in range(1, iters + 1):
        model.update_lr(it, iters)
        i = int(rng.choice(train))
        img, radii, screen = model.render(cams[i])
        g = imgs[i].float() / 255.0
        if hood_t is not None:                                    # bonnet pixels: replaced by the target so neither L1 nor SSIM sees a difference there
            img = img * keep_t + g * (1 - keep_t)
        loss = 0.8 * (img - g).abs().mean() + 0.2 * (1.0 - ssim(img, g))
        loss.backward()
        with torch.no_grad():
            if DENSIFY:
                vis = radii > 0
                model.max_radii[vis] = torch.maximum(model.max_radii[vis], radii[vis].float())
                if it < iters // 2:
                    model.accumulate(screen.grad, vis)
            model.opt.step()
            model.opt.zero_grad(set_to_none=True)
            if DENSIFY and 500 <= it < iters // 2 and it % 100 == 0:
                model.densify_and_prune()
            if it % 3000 == 0 and (not DENSIFY or it < iters // 2):
                model.reset_opacity()
    res = {"gaussians": len(model.xyz), "seconds": time.time() - t0}
    with torch.no_grad():
        for s in np.unique(sess):
            if not (held & (sess == s)).any():
                continue
            ps, ss = [], []
            for i in np.nonzero((sess == s) & held)[0]:
                img = model.render(cams[i])[0].clamp(0, 1)
                gt = imgs[i].float() / 255.0
                ps.append(psnr(img, gt))
                ss.append(ssim_m(img, gt))
            res[str(s)] = {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "n": len(ps)}
        res["all_psnr"] = float(np.mean([res[str(s)]["psnr"] for s in np.unique(sess) if str(s) in res]))
        tr = train[:: max(1, len(train) // 12)]
        res["train_views"] = {"psnr": float(np.mean([psnr(model.render(cams[i])[0].clamp(0, 1), imgs[i].float() / 255.0) for i in tr])),
                              "ssim": float(np.mean([ssim_m(model.render(cams[i])[0].clamp(0, 1), imgs[i].float() / 255.0) for i in tr]))}
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            for k, i in enumerate(tr[:4]):
                row = torch.cat([imgs[i].float() / 255.0, model.render(cams[i])[0].clamp(0, 1)], 2).permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(str(save_dir / f"{cond}_TRAIN_{k}.jpg"), (row[..., ::-1] * 255).astype(np.uint8))
        mean_img = torch.stack([imgs[i].float() / 255.0 for i in train[::5]]).mean(0)
        res["mean_image_baseline"] = {"psnr": float(np.mean([psnr(mean_img, imgs[i].float() / 255.0) for i in np.nonzero(held)[0]])),
                                      "ssim": float(np.mean([ssim_m(mean_img, imgs[i].float() / 255.0) for i in np.nonzero(held)[0]]))}
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            hi = np.nonzero(held)[0]
            for k in np.linspace(0, len(hi) - 1, 4).astype(int):
                i = hi[k]
                img = model.render(cams[i])[0].clamp(0, 1)
                row = torch.cat([imgs[i].float() / 255.0, img], 2).permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(str(save_dir / f"{cond}_{int(k):04d}.jpg"), (row[..., ::-1] * 255).astype(np.uint8))
    log(f"[{cond}] {json.dumps(res)}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--ms", type=Path, default=Path("outputs/phase3/ms"))
    ap.add_argument("--conditions", nargs="+", default=["naive", "fused"])
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--voxel", type=float, default=0.15)
    ap.add_argument("--seed-mode", default="dense", choices=["dense", "hybrid", "radar"])
    ap.add_argument("--hood", type=Path, default=None)
    ap.add_argument("--densify", action="store_true")
    ap.add_argument("--xyz-lr", type=float, default=1.0)
    ap.add_argument("--scale-k", type=float, default=1.0)
    ap.add_argument("--op-other", type=float, default=0.7)
    ap.add_argument("--save-renders", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    global VOXEL, XYZ_LR, SCALE_K, OP_OTHER, SEED_MODE, HOOD, DENSIFY
    VOXEL, XYZ_LR, SCALE_K, OP_OTHER, SEED_MODE, DENSIFY = a.voxel, a.xyz_lr, a.scale_k, a.op_other, a.seed_mode, a.densify
    HOOD = np.load(a.hood) if a.hood else None
    repo = a.repo.resolve()
    rig = CpRig(repo)
    Z = np.load(a.ms / "poses.npz")
    regions = json.loads((a.ms / "region.json").read_text())["sessions"]
    caches = {n: mc.load_cache(repo, n) for n in mc.NAMES}
    pkl = a.ms / "dvs_priors.pkl"
    if pkl.exists():
        pc = pickle.loads(pkl.read_bytes())
        print(f"image priors loaded from {pkl}", flush=True)
    else:
        pr = ImagePriors(focal_px=rig.K[0, 0])
        pc = cache_priors(a.ms, pr)
        pkl.write_bytes(pickle.dumps(pc))
        del pr
    log = lambda s: print(s, flush=True)
    results = {}
    for cond in a.conditions:
        torch.manual_seed(0)
        seeds, cams, imgs, sess = build_condition_seeds(cond, repo, rig, caches, Z, regions, pc, a.holdout)
        results[cond] = train_and_score(cond, seeds, cams, imgs, sess, a.iters, log, a.holdout, a.save_renders)
        del imgs, cams, seeds
        torch.cuda.empty_cache()
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
