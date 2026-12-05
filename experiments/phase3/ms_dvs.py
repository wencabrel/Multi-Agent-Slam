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
from core.map_optimizer.sky_env import SkyEnv  # noqa: E402
from core.map_optimizer.geometry import CpRig, rasterizer_matrices, undistort_maps  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

VOXEL = 0.15
MAX_DEPTH = 25.0
SCALE_K = 1.0
OP_OTHER = 0.7
SEED_MODE = "dense"                                          # radar: radar seeds only (standard baseline); dense: every valid pixel; hybrid: radar + ground (<= 12 m) + sky + far field (>= 20 m), near coverage from training
HOOD = None                                                   # [480, 640] bool: the car bonnet (static in all loop images): no seeds, no loss, no scoring
DENSIFY = False
GRAD_THRESH = 5e-4                                            # densification threshold on the accumulated screen-space gradient (paper: 5e-4)
DENSIFY_UNTIL = 0.5                                           # fraction of the iterations during which Gaussians are added
MV_WINDOW = 0                                                 # multi-view overlap regularisation (Super4DR IV-D, own simpler variant): for every training step, also render two neighbouring images (|i - j| <= MV_WINDOW frames) and add their L1 to the loss, so Gaussians must render consistently across views (reduces overfitting of high-density maps)
MV_WEIGHT = 0.3
HOLDOUT_GAP = 1                                               # g > 1: held-out frames are spaced 4g apart and the real images within +-(g-1) frames of each are removed from training (a map is judged where interpolation between real photos fails)
DEPTH_W = 0.0                                                 # weight of the depth loss (relative L1 between the rendered depth and the radar-anchored monocular depth prior); 0 = off
DEPTH_MAX = 30.0                                              # the prior is trusted up to this depth (m)
FAR_OTHER = 18.0                                              # radar_plus: foliage ('other' class) image seeds are kept up to this depth (m)
FAR_BUILDING = 25.0                                           # ... building seeds up to this depth
ANISO_MAX = 0.0                                               # hard limit on the ratio between the longest and the shortest Gaussian axis (0 = off): stops needle-like Gaussians stretched along viewing rays (streaks, radial fans)
SAVE_MODEL = None                                             # path: dump the trained Gaussians (+ sky map) for offline analysis
SKY_PRUNE = False                                             # Super4DR sky-floater decoupling: at the end of densification, prune Gaussians that project into the sky mask across many views
EVAL_EVERY = 0                                                # log train / held-out PSNR every this many iterations (learning curve)
SKY_ENV = False                                               # explicit sky model composited behind the Gaussians (core/map_optimizer/sky_env.py)
THROTTLE_MS = 0.0                                             # idle time after every training step (ms): leaves the GPU free for the desktop that shares it
TIME_OFFSET = 0.0                                             # seconds added to the image timestamps before the camera pose is interpolated (NTU4DRadLM has no camera-radar time sync)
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


def cache_priors(ms, pr, names=mc.NAMES):
    """per image: a small dict {depth, valid, sky, road, building} on CPU (uint8 masks), for the given sessions."""
    out = {}
    for n in names:
        it = np.load(ms / n / "img_t.npy")
        items = []
        for i in range(len(it)):
            im = Image.open(ms / n / "img" / f"{i:05d}.jpg").convert("RGB")
            P = pr(im)
            items.append({"depth": P.depth.astype(np.float32), "valid": P.valid, "sky": P.sky, "road": P.road, "building": P.building})
        out[n] = items
        print(f"  priors {n}: {len(items)} images", flush=True)
    return out


def load_priors(ms, sessions, rig):
    """image priors of the given sessions only (one pickle per session: loading the combined cache of all three costs about 2 GB of RAM per process; six parallel processes took a 31 GB machine
    down on 2026-12-02).  A missing per-session file is made by splitting the combined cache once, or computed."""
    out, missing = {}, []
    for n in sessions:
        f = ms / f"dvs_priors_{n}.pkl"
        if f.exists():
            out[n] = pickle.loads(f.read_bytes())
        else:
            missing.append(n)
    if missing:
        full = ms / "dvs_priors.pkl"
        if full.exists():
            allp = pickle.loads(full.read_bytes())
            for n in allp:
                (ms / f"dvs_priors_{n}.pkl").write_bytes(pickle.dumps(allp[n]))
            out.update({n: allp[n] for n in missing})
            del allp
        else:
            pr = ImagePriors(focal_px=rig.K[0, 0])
            got = cache_priors(ms, pr, missing)
            for n, v in got.items():
                (ms / f"dvs_priors_{n}.pkl").write_bytes(pickle.dumps(v))
            out.update(got)
            del pr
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
    cams, imgs, sess, img_idx, dep_priors = [], [], [], [], []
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
            wc = at(ti + TIME_OFFSET) @ np.linalg.inv(rig.C)
            im = cv2.imread(f"outputs/phase3/ms/{n}/img/{i:05d}.jpg")
            im = cv2.remap(im, mapx, mapy, cv2.INTER_LINEAR)
            wv, full, ctr, tx, ty = rasterizer_matrices(wc, rig.K, rig.size)
            T = lambda a: torch.tensor(a, dtype=torch.float32, device="cuda")
            cams.append({"K": rig.K, "world_cam": wc, "world_view": T(wv), "full_proj": T(full), "center": T(ctr), "tanx": float(tx), "tany": float(ty), "W": rig.size[0], "H": rig.size[1]})
            imgs.append(torch.from_numpy(np.ascontiguousarray(im[..., ::-1])).permute(2, 0, 1).cuda())
            sess.append(n); img_idx.append(i); dep_priors.append(None)
            if not use_seeds or SEED_MODE == "radar":                  # radar-only: no image priors needed (radar seeds are already added above)
                continue
            if pc.get(n) is None:                                        # safety: if priors weren't loaded for this session we can't seed from images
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
            class _Pri: pass
            lp = _Pri()
            lp.depth = scaled["depth"] * s
            lp.valid, lp.sky, lp.road, lp.building = scaled["valid"], scaled["sky"], scaled["road"], scaled["building"]
            if HOOD is not None:
                lp.reject = HOOD
            if DEPTH_W > 0:                                                           # the prior lives in the raw (distorted) image: bring depth and validity to the undistorted frame the model renders in
                dep_priors[-1] = (cv2.remap(lp.depth.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR), cv2.remap(lp.valid.astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST).astype(bool))
            xi, ci, cli, fpi = seeds_from_image(lp, wc, rig.K, rig.dist, im, max_depth=MAX_DEPTH)
            if SEED_MODE == "hybrid":                                                # near road, building up to 25 m, foliage ("other") up to 15 m (depth accurate there), sky (sky_env handles sky separately: drop these here)
                dseed = fpi * rig.K[0, 0] / 4.0
                kh = ((cli == 1) & (dseed <= 15.0)) | ((cli == 2) & (dseed <= 25.0)) | ((cli == 0) & (dseed <= 15.0))
                xi, ci, cli, fpi = xi[kh], ci[kh], cli[kh], fpi[kh]
            elif SEED_MODE == "radar_plus":                                          # radar covers structural surfaces (walls, posts); foliage, road and buildings need image seeds; sky handled by sky_env
                dseed = fpi * rig.K[0, 0] / 4.0
                kh = ((cli == 0) & (dseed >= 2.0) & (dseed <= FAR_OTHER)) | ((cli == 1) & (dseed <= 15.0)) | ((cli == 2) & (dseed <= FAR_BUILDING))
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
    return seeds, cams, imgs, np.array(sess), np.array(img_idx), dep_priors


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


def train_and_score(cond, seeds, cams, imgs, sess, img_idx, pc_sky_all, dep_priors, iters, log, holdout=None, save_dir=None):
    n = len(cams)
    held = np.zeros(n, bool)
    if holdout is not None:
        held[sess == holdout] = True
    elif HOLDOUT_GAP > 1:
        g = HOLDOUT_GAP
        excl = np.zeros(n, bool)
        for s in np.unique(sess):
            ii = np.nonzero(sess == s)[0]
            for k in range(g + 2, len(ii) - g, 4 * g):
                held[ii[k]] = True
                excl[ii[max(0, k - g + 1) : k + g]] = True
        excl &= ~held
        log(f"[{cond}] gap protocol g={g} (about {0.4 * g:.1f} m each side): held-out {int(held.sum())}, removed from training {int(excl.sum())}")
    else:
        for s in np.unique(sess):
            ii = np.nonzero(sess == s)[0]
            held[ii[::8]] = True
    if holdout is None and HOLDOUT_GAP > 1:
        train = np.nonzero(~held & ~excl)[0]
    else:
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
    env = SkyEnv(n, cams[0]["K"], (cams[0]["W"], cams[0]["H"])) if SKY_ENV else None
    env_opt = torch.optim.Adam([{"params": [env.grid], "lr": 0.01}, {"params": [env.log_gain], "lr": 0.002}]) if env is not None else None
    Rt = [torch.tensor(c["world_cam"][:3, :3], dtype=torch.float32, device="cuda") for c in cams]

    def rendered(i):
        """Gaussians composited over the sky model (if any): image = C + (1 - alpha) * sky(direction)."""
        img, radii, screen = model.render(cams[i])
        if env is not None:
            img = img + (1.0 - model.render_alpha(cams[i])) * env.colors(Rt[i], i)
        return img, radii, screen

    log(f"[{cond}] explicit sky model: {'ON' if env is not None else 'off'}")
    hood_t = torch.tensor(HOOD, device="cuda") if HOOD is not None else None
    dep_t = [None if d is None else (torch.tensor(d[0], device="cuda"), torch.tensor(d[1], device="cuda")) for d in dep_priors] if DEPTH_W > 0 else None
    log(f"[{cond}] depth loss: {'ON, weight %.2f, prior trusted up to %.0f m, %d images with a prior' % (DEPTH_W, DEPTH_MAX, sum(d is not None for d in dep_t)) if dep_t is not None else 'off'}")
    keep_t = (~hood_t).float()[None] if hood_t is not None else None
    import resource

    log(f"[{cond}] peak host RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    d_end = int(DENSIFY_UNTIL * iters)
    tr_eval = train[:: max(1, len(train) // 12)]
    ho_eval = np.nonzero(held)[0]

    def mean_psnr(idx):
        with torch.no_grad():
            return float(np.mean([psnr(rendered(int(i))[0].clamp(0, 1), imgs[i].float() / 255.0) for i in idx]))
    t0 = time.time()
    rng = np.random.default_rng(0)
    for it in range(1, iters + 1):
        model.update_lr(it, iters)
        i = int(rng.choice(train))
        img, radii, screen = rendered(i)
        g = imgs[i].float() / 255.0
        if hood_t is not None:                                    # bonnet pixels: replaced by the target so neither L1 nor SSIM sees a difference there
            img = img * keep_t + g * (1 - keep_t)
        loss = 0.8 * (img - g).abs().mean() + 0.2 * (1.0 - ssim(img, g))
        if MV_WINDOW > 0:                                          # pick a nearby training image (same session, within MV_WINDOW frames of i, not itself) and add its L1 as a consistency term
            same = np.nonzero((sess == sess[i]) & (np.abs(np.arange(n) - i) <= MV_WINDOW) & (np.arange(n) != i))[0]
            same = np.intersect1d(same, train)
            if len(same):
                j = int(rng.choice(same))
                img_j, _, _ = rendered(j)
                g_j = imgs[j].float() / 255.0
                if hood_t is not None:
                    img_j = img_j * keep_t + g_j * (1 - keep_t)
                loss = loss + MV_WEIGHT * (img_j - g_j).abs().mean()
        if dep_t is not None and dep_t[i] is not None:               # depth loss: pin the depth along the viewing ray (forward motion gives no parallax there: photometric loss alone cannot)
            dd, aa = model.render_depth(cams[i])
            prior, vmask = dep_t[i]
            dm = vmask & (aa[0] > 0.3) & (prior > 1.0) & (prior < DEPTH_MAX)
            if hood_t is not None:
                dm = dm & ~hood_t
            if dm.any():
                loss = loss + DEPTH_W * ((dd[0] - prior).abs() / prior)[dm].mean()
        if env is not None:                                       # smooth sky map; per-image gain small and zero-mean (grid and gain share a global scale)
            loss = loss + 0.02 * env.tv() + 0.1 * (env.log_gain ** 2).mean() + env.log_gain.mean() ** 2
        loss.backward()
        with torch.no_grad():
            if env_opt is not None:
                env_opt.step()
                env_opt.zero_grad(set_to_none=True)
            if DENSIFY:
                vis = radii > 0
                model.max_radii[vis] = torch.maximum(model.max_radii[vis], radii[vis].float())
                if it < d_end:
                    model.accumulate(screen.grad, vis)
            model.opt.step()
            model.opt.zero_grad(set_to_none=True)
            if ANISO_MAX > 0:
                model.limit_anisotropy(ANISO_MAX)
            if DENSIFY and 500 <= it < d_end and it % 100 == 0:
                model.densify_and_prune(grad_thresh=GRAD_THRESH)
            if SKY_PRUNE and it == d_end and env is not None:                          # once, at the end of densification, before the sky model stabilises alone
                tj = [int(j) for j in train]                                             # TRAINING cameras only: the masks of held-out images must not shape the map
                sky_masks = torch.stack([torch.tensor(pc_sky_all[sess[j]][img_idx[j]]["sky"], dtype=torch.bool, device="cuda") for j in tj])
                cams_data = [(cams[j]["world_view"], cams[j]["K"], cams[j]["W"], cams[j]["H"]) for j in tj]
                n_drop = model.prune_sky_floaters(cams_data, sky_masks, min_views=3, sky_hit_ratio=0.6)
                log(f"[{cond}] sky-floater prune at it {it}: dropped {n_drop} Gaussians (now {len(model.xyz)})")
                del sky_masks
            if it % 3000 == 0 and (not DENSIFY or it < d_end):
                model.reset_opacity()
        if EVAL_EVERY and it % EVAL_EVERY == 0:
            at_limit = float(((model.scaling.max(1).values - model.scaling.min(1).values) >= float(np.log(ANISO_MAX)) - 1e-3).float().mean()) if ANISO_MAX > 0 else float("nan")
            log(f"[{cond}] it {it}: Gaussians {len(model.xyz)} | train {mean_psnr(tr_eval):.2f} | held-out {mean_psnr(ho_eval):.2f} | at anisotropy limit {100 * at_limit:.0f}%")
        if THROTTLE_MS:
            torch.cuda.synchronize()
            time.sleep(THROTTLE_MS / 1000.0)
    res = {"gaussians": len(model.xyz), "seconds": time.time() - t0, "sky_env": bool(SKY_ENV)}
    res["aniso_max"] = ANISO_MAX
    if SAVE_MODEL is not None:
        np.savez_compressed(SAVE_MODEL, xyz=model.xyz.detach().cpu().numpy(), f_dc=model.f_dc.detach().cpu().numpy(), opacity=model.opacity.detach().cpu().numpy(), scaling=model.scaling.detach().cpu().numpy(), rotation=model.rotation.detach().cpu().numpy(), sky=(env.grid.detach().cpu().numpy() if env is not None else np.zeros(1)))
    with torch.no_grad():
        for s in np.unique(sess):
            if not (held & (sess == s)).any():
                continue
            ps, ss, ids, nn = [], [], [], []
            for i in np.nonzero((sess == s) & held)[0]:
                img = rendered(i)[0].clamp(0, 1)
                gt = imgs[i].float() / 255.0
                ps.append(psnr(img, gt))
                ss.append(ssim_m(img, gt))
                ids.append(int(i))
                nn.append(float(np.linalg.norm(cc[train] - cc[i], axis=1).min()))          # distance (m) to the nearest TRAINING camera: how much data the map has around this view
            res[str(s)] = {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "n": len(ps), "per_image_psnr": ps, "per_image_ssim": ss, "image_ids": ids, "nearest_train_cam_m": nn}
        res["all_psnr"] = float(np.mean([res[str(s)]["psnr"] for s in np.unique(sess) if str(s) in res]))
        tr = train[:: max(1, len(train) // 12)]
        res["train_views"] = {"psnr": float(np.mean([psnr(rendered(i)[0].clamp(0, 1), imgs[i].float() / 255.0) for i in tr])),
                              "ssim": float(np.mean([ssim_m(rendered(i)[0].clamp(0, 1), imgs[i].float() / 255.0) for i in tr]))}
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            for k, i in enumerate(tr[:4]):
                row = torch.cat([imgs[i].float() / 255.0, rendered(i)[0].clamp(0, 1)], 2).permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(str(save_dir / f"{cond}_TRAIN_{k}.jpg"), (row[..., ::-1] * 255).astype(np.uint8))
        mean_img = torch.stack([imgs[i].float() / 255.0 for i in train[::5]]).mean(0)
        res["mean_image_baseline"] = {"psnr": float(np.mean([psnr(mean_img, imgs[i].float() / 255.0) for i in np.nonzero(held)[0]])),
                                      "ssim": float(np.mean([ssim_m(mean_img, imgs[i].float() / 255.0) for i in np.nonzero(held)[0]]))}
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            hi = np.nonzero(held)[0]
            for k in np.linspace(0, len(hi) - 1, 4).astype(int):
                i = hi[k]
                img = rendered(i)[0].clamp(0, 1)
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
    ap.add_argument("--seed-mode", default="dense", choices=["dense", "hybrid", "radar", "radar_plus"])
    ap.add_argument("--hood", type=Path, default=None)
    ap.add_argument("--densify", action="store_true")
    ap.add_argument("--time-offset", type=float, default=0.0)
    ap.add_argument("--throttle-ms", type=float, default=0.0)
    ap.add_argument("--sky-env", action="store_true")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--mv-window", type=int, default=0)
    ap.add_argument("--mv-weight", type=float, default=0.3)
    ap.add_argument("--sky-prune", action="store_true")
    ap.add_argument("--aniso-max", type=float, default=0.0)
    ap.add_argument("--far-other", type=float, default=18.0)
    ap.add_argument("--depth-weight", type=float, default=0.0)
    ap.add_argument("--holdout-gap", type=int, default=1)
    ap.add_argument("--depth-max", type=float, default=30.0)
    ap.add_argument("--far-building", type=float, default=25.0)
    ap.add_argument("--save-model", type=Path, default=None)
    ap.add_argument("--grad-thresh", type=float, default=5e-4)
    ap.add_argument("--densify-until", type=float, default=0.5)
    ap.add_argument("--xyz-lr", type=float, default=1.0)
    ap.add_argument("--scale-k", type=float, default=1.0)
    ap.add_argument("--op-other", type=float, default=0.7)
    ap.add_argument("--save-renders", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    global VOXEL, XYZ_LR, SCALE_K, OP_OTHER, SEED_MODE, HOOD, DENSIFY, TIME_OFFSET, THROTTLE_MS, GRAD_THRESH, DENSIFY_UNTIL, SKY_ENV, EVAL_EVERY, MV_WINDOW, MV_WEIGHT, SKY_PRUNE, ANISO_MAX, SAVE_MODEL, FAR_OTHER, FAR_BUILDING, DEPTH_W, DEPTH_MAX, HOLDOUT_GAP
    TIME_OFFSET, THROTTLE_MS, GRAD_THRESH, DENSIFY_UNTIL, SKY_ENV = a.time_offset, a.throttle_ms, a.grad_thresh, a.densify_until, a.sky_env
    EVAL_EVERY, MV_WINDOW, MV_WEIGHT, SKY_PRUNE, ANISO_MAX, SAVE_MODEL = a.eval_every, a.mv_window, a.mv_weight, a.sky_prune, a.aniso_max, a.save_model
    FAR_OTHER, FAR_BUILDING = a.far_other, a.far_building
    DEPTH_W, DEPTH_MAX, HOLDOUT_GAP = a.depth_weight, a.depth_max, a.holdout_gap
    VOXEL, XYZ_LR, SCALE_K, OP_OTHER, SEED_MODE, DENSIFY = a.voxel, a.xyz_lr, a.scale_k, a.op_other, a.seed_mode, a.densify
    HOOD = np.load(a.hood) if a.hood else None
    repo = a.repo.resolve()
    rig = CpRig(repo)
    Z = np.load(a.ms / "poses.npz")
    regions = json.loads((a.ms / "region.json").read_text())["sessions"]
    caches = {n: mc.load_cache(repo, n) for n in mc.NAMES}
    needed = set()
    for cond in a.conditions:
        needed |= {cond.split("-", 1)[1]} if cond.startswith(("single-", "gt-")) else set(mc.NAMES)
    pc = {} if a.seed_mode == "radar" else load_priors(a.ms, sorted(needed), rig)                   # radar-only needs no image priors; all other modes do
    print(f"image priors for {sorted(pc)} ({'none needed in radar mode' if a.seed_mode == 'radar' else 'loaded'})", flush=True)
    log = lambda s: print(s, flush=True)
    results = {}
    for cond in a.conditions:
        torch.manual_seed(0)
        seeds, cams, imgs, sess, img_idx, dep_priors = build_condition_seeds(cond, repo, rig, caches, Z, regions, pc, a.holdout)
        results[cond] = train_and_score(cond, seeds, cams, imgs, sess, img_idx, pc, dep_priors, a.iters, log, a.holdout, a.save_renders)
        del imgs, cams, seeds
        torch.cuda.empty_cache()
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
