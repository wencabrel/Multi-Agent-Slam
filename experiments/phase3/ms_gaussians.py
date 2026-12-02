"""Phase 3, multi-session: a Gaussian map of the three NTU loop sessions in a shared region, under different pose conditions, scored on held-out camera views (reference-free: no GPS, no LiDAR).

CONDITIONS (same images, same seeds recipe, same training; only the poses of the sessions differ):
  naive : consensus rigid placement of the sessions, no drift correction (z uncorrected)
  fused : the validated Phase 6 fusion (cross + within-session edges, drift field, vertical correction)
  single-<s> : session s alone (its own odometry; no other session)
If the sessions are aligned, Gaussians of different passes coincide and held-out views render sharply; misalignment ghosts the passes and lowers PSNR / SSIM.  Held-out = every 8th image of each session.

Seeds: radar returns (3-30 m) of the region frames in the condition frame, voxel 0.25 m keeping the strongest return, 25 % kept, opacity from radar power; plus depth-assisted ground completion
(road mask x metric depth, plane-aligned to the radar ground plane of the condition poses).

usage: PYTHONPATH=. python experiments/phase3/ms_gaussians.py --repo . --ms outputs/phase3/ms --conditions naive fused single-loop1 [--iters 10000]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ms_common as mc  # noqa: E402
import stage1 as s1  # noqa: E402
from adapters.depth_prior import ImagePriors, anchor_scale  # noqa: E402
from core.map_optimizer.gaussians import GaussianModel, ssim  # noqa: E402
from core.map_optimizer.geometry import CpRig, rasterizer_matrices, undistort_maps  # noqa: E402
from core.map_optimizer.growth import align_ground, fit_plane_ransac  # noqa: E402

GROUND_MAX_DEPTH = 12.0
MAX_IMAGES = 10**9                                           # smoke-test cap per session (--max-images)


def radar_pose_fn(R, p, t):
    """interpolated radar pose 4x4 at any time within the frames."""
    sl = Slerp(t, Rotation.from_matrix(R))

    def at(x):
        x = float(np.clip(x, t[0], t[-1]))
        T = np.eye(4)
        T[:3, :3] = sl([x]).as_matrix()[0]
        T[:3, 3] = [np.interp(x, t, p[:, k]) for k in range(3)]
        return T

    return at


def image_priors_cache(ms, repo, rig, caches, regions, pr):
    """per image, pose-independent: ground candidates in the camera frame (road x anchored depth), their RGB, and the radar points on the road (radar frame) with their frame index."""
    out = {}
    Rc, Tc = rig.C[:3, :3], rig.C[:3, 3]
    for n in mc.NAMES:
        it = np.load(ms / n / "img_t.npy")
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{n}_oculii_ro.npz", allow_pickle=True)
        pts, off, t = z["pts"], z["offsets"], z["t"]
        items = []
        for i in range(min(len(it), MAX_IMAGES)):
            im = Image.open(ms / n / "img" / f"{i:05d}.jpg").convert("RGB")
            P = pr(im)
            f = int(np.argmin(abs(t - it[i])))
            gs = np.arange(max(f - 2, 0), min(f + 3, len(t)))
            X = np.concatenate([pts[off[g] : off[g + 1], :3] for g in gs]).astype(float)
            gi = np.concatenate([np.full(off[g + 1] - off[g], g) for g in gs])
            pc = X @ Rc.T + Tc
            m = pc[:, 2] > 3
            uv, _ = cv2.projectPoints(pc[m], np.zeros(3), np.zeros(3), rig.K, rig.dist)
            uv = uv[:, 0]
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < 639) & (uv[:, 1] >= 0) & (uv[:, 1] < 479)
            uvi = uv[ok].astype(int)
            depth = P.depth * anchor_scale(P.depth, P.valid, uvi, pc[m][ok, 2])
            road_r = P.road[uvi[:, 1], uvi[:, 0]] & (pc[m][ok, 2] < 30)
            vs, us = np.mgrid[0:480:3, 0:640:3]
            vs, us = vs.ravel(), us.ravel()
            sel = P.road[vs, us] & P.valid[vs, us] & (depth[vs, us] < 30)
            u, v = us[sel], vs[sel]
            d = depth[v, u]
            ray = cv2.undistortPoints(np.stack([u, v], 1).astype(np.float64)[:, None], rig.K, rig.dist)[:, 0]
            items.append({"pcam": np.concatenate([ray * d[:, None], d[:, None]], 1), "d": d, "rgb": np.array(im)[v, u] / 255.0, "xr": X[m][ok][road_r], "gi": gi[m][ok][road_r]})
        out[n] = items
        print(f"  priors {n}: {len(items)} images", flush=True)
    return out


def build_condition(cond, ms, repo, rig, caches, Z, regions, pc, rng, seed_sessions=None):
    """-> seeds (xyz, rgb or None, power), cameras (list of dict), image arrays, per-image session id."""
    sessions = [cond.split("-", 1)[1]] if cond.startswith("single-") else list(mc.NAMES)
    seed_pts, seed_pw, cams, imgs, sess, ground_pts, ground_rgb = [], [], [], [], [], [], []
    mapx, mapy = undistort_maps(rig.K, rig.dist, rig.size)
    for n in sessions:
        c = caches[n]
        tk, P0 = Z[f"t_{n}"], Z[f"P0_{n}"]
        if cond == "naive":
            R, p = mc.frame_poses(c, tk, P0, Z[f"PB_{n}"], None)
        elif cond == "fused":
            R, p = mc.frame_poses(c, tk, P0, Z[f"F_{n}"], Z[f"C_{n}"])
        else:                                                      # single session: its own odometry frame (identity correction)
            R, p = c["R"].astype(float), c["p"].astype(float)
        at = radar_pose_fn(R, p, c["t"])
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{n}_oculii_ro.npz", allow_pickle=True)
        pts, off = z["pts"], z["offsets"]
        use = seed_sessions is None or n in seed_sessions            # a held-out session contributes cameras (to be scored) but NO seeds and NO ground points
        for f in (regions[n]["frames"] if use else []):
            X = pts[off[f] : off[f + 1]].astype(float)
            r = np.linalg.norm(X[:, :3], axis=1)
            X = X[(r >= 3) & (r <= 30)]
            seed_pts.append(X[:, :3] @ R[f].T + p[f])
            seed_pw.append(X[:, 3])                              # cache columns: x y z, raw strength (power), strength normalised per range bin
        it = np.load(ms / n / "img_t.npy")
        for i, ti in enumerate(it[:MAX_IMAGES]):
            wc = at(ti) @ np.linalg.inv(rig.C)
            im = cv2.imread(str(ms / n / "img" / f"{i:05d}.jpg"))
            im = cv2.remap(im, mapx, mapy, cv2.INTER_LINEAR)[..., ::-1]
            wv, full, ctr, tx, ty = rasterizer_matrices(wc, rig.K, rig.size)
            T = lambda a: torch.tensor(a, dtype=torch.float32, device="cuda")
            cams.append({"K": rig.K, "world_cam": wc, "world_view": T(wv), "full_proj": T(full), "center": T(ctr), "tanx": float(tx), "tany": float(ty), "W": rig.size[0], "H": rig.size[1]})
            imgs.append(torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).cuda())
            sess.append(n)
            # ground completion for this image under the condition poses
            it_ = pc[n][i]
            if not use or len(it_["xr"]) < 100:
                continue
            Wv = it_["pcam"] @ wc[:3, :3].T + wc[:3, 3]
            Xw = np.einsum("nij,nj->ni", R[it_["gi"]], it_["xr"]) + p[it_["gi"]]
            pr_ = fit_plane_ransac(Xw)
            pv = fit_plane_ransac(Wv)
            if pr_ is None or pv is None:
                continue
            Wa, (tilt, shift) = align_ground(Wv, pv, pr_)
            if shift == 0.0:
                continue
            k = it_["d"] < GROUND_MAX_DEPTH
            ground_pts.append(Wa[k])
            ground_rgb.append(it_["rgb"][k])
    XYZ, PW = np.concatenate(seed_pts), np.concatenate(seed_pw)
    keep = voxel_keep(XYZ, 0.25, PW)
    XYZ, PW = XYZ[keep], PW[keep]
    k25 = rng.random(len(XYZ)) < 0.25
    XYZ, PW = XYZ[k25], PW[k25]
    G = np.concatenate(ground_pts) if ground_pts else np.zeros((0, 3))
    GC = np.concatenate(ground_rgb) if ground_rgb else np.zeros((0, 3))
    if len(G):
        gk = voxel_keep(G, 0.25, None)
        G, GC = G[gk], GC[gk]
    return XYZ, PW, G, GC, cams, imgs, np.array(sess)


def voxel_keep(p, v, score):
    k = np.floor(p[:, :3] / v).astype(np.int64)
    k -= k.min(0)
    key = (k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]) * (k[:, 2].max() + 1) + k[:, 2]
    if score is None:
        return np.unique(key, return_index=True)[1]
    order = np.argsort(-score, kind="stable")
    return order[np.unique(key[order], return_index=True)[1]]


def train_and_score(cond, XYZ, PW, G, GC, cams, imgs, sess, iters, rng, log, held_session=None, save_dir=None):
    pts = np.concatenate([XYZ, G]) if len(G) else XYZ
    power = np.concatenate([PW, np.full(len(G), np.percentile(PW, 75))]) if len(G) else PW
    n = len(cams)
    held = np.zeros(n, bool)
    if held_session is not None:                                      # whole-session hold-out: the map is trained on the other sessions only
        held[sess == held_session] = True
    else:
        for s in np.unique(sess):
            ii = np.nonzero(sess == s)[0]
            held[ii[::8]] = True
    train = np.nonzero(~held)[0]
    col, seen = s1.init_colours(pts, cams, imgs, "cuda")
    if len(G):
        col[-len(G):] = GC
    cc = np.array([c["world_cam"][:3, 3] for c in cams])
    extent = float(1.1 * np.linalg.norm(cc - cc.mean(0), axis=1).max())
    p10, p90 = float(np.percentile(power, 10)), float(np.percentile(power, 90))
    op0 = 0.05 + 0.55 * np.clip((power - p10) / max(p90 - p10, 1e-6), 0, 1).astype(np.float32)
    model = GaussianModel(pts, col, extent, "cuda", init_opacity=op0)
    log(f"[{cond}] images {n} (train {len(train)}, held-out {int(held.sum())}), seeds: radar {len(XYZ)} + ground {len(G)}, extent {extent:.0f} m, colour seen {100 * seen:.0f}%")
    dens_end = iters // 2
    t0 = time.time()
    for it in range(1, iters + 1):
        model.update_lr(it, iters)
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
    res = {"gaussians": len(model.xyz), "seconds": time.time() - t0}
    with torch.no_grad():
        for s in np.unique(sess):
            if not (held & (sess == s)).any():
                continue
            ps, ss = [], []
            for i in np.nonzero((sess == s) & held)[0]:
                img = model.render(cams[i])[0].clamp(0, 1)
                gt = imgs[i].float() / 255.0
                ps.append(float(-10 * torch.log10(((img - gt) ** 2).mean())))
                ss.append(float(ssim(img, gt)))
            res[str(s)] = {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "n": len(ps)}
        res["all_psnr"] = float(np.mean([res[str(s)]["psnr"] for s in np.unique(sess) if str(s) in res]))
        # trivial reference: the mean training image as the prediction for every held-out image (what PSNR / SSIM does "no map at all" get)
        mean_img = torch.stack([imgs[i].float() / 255.0 for i in train[::5]]).mean(0)
        res["mean_image_baseline"] = {"psnr": float(np.mean([float(-10 * torch.log10(((mean_img - imgs[i].float() / 255.0) ** 2).mean())) for i in np.nonzero(held)[0]])),
                                      "ssim": float(np.mean([float(ssim(mean_img, imgs[i].float() / 255.0)) for i in np.nonzero(held)[0]]))}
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
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-images", type=int, default=10**9)
    ap.add_argument("--save-renders", type=Path, default=None)
    ap.add_argument("--holdout", default=None, help="whole-session hold-out: train on the other sessions, score on all images of this one (e.g. loop2)")
    a = ap.parse_args()
    global MAX_IMAGES
    MAX_IMAGES = a.max_images
    repo = a.repo.resolve()
    rig = CpRig(repo)
    Z = np.load(a.ms / "poses.npz")
    regions = json.loads((a.ms / "region.json").read_text())["sessions"]
    caches = {n: mc.load_cache(repo, n) for n in mc.NAMES}
    pr = ImagePriors(focal_px=rig.K[0, 0])
    log = lambda s: print(s, flush=True)
    import pickle

    pkl = a.ms / "priors.pkl"
    if pkl.exists() and a.max_images >= 10**9:
        pc = pickle.loads(pkl.read_bytes())
        log(f"image priors loaded from {pkl}")
    else:
        log("computing image priors (depth, road mask, anchored scale) once; they do not depend on poses")
        pc = image_priors_cache(a.ms, repo, rig, caches, regions, pr)
        if a.max_images >= 10**9:
            pkl.write_bytes(pickle.dumps(pc))
    del pr
    torch.cuda.empty_cache()
    results = {}
    for cond in a.conditions:
        rng = np.random.default_rng(0)
        torch.manual_seed(0)
        seeds = [n for n in mc.NAMES if n != a.holdout] if a.holdout else None
        XYZ, PW, G, GC, cams, imgs, sess = build_condition(cond, a.ms, repo, rig, caches, Z, regions, pc, rng, seeds)
        results[cond] = train_and_score(cond, XYZ, PW, G, GC, cams, imgs, sess, a.iters, np.random.default_rng(0), log, a.holdout, a.save_renders)
        del imgs, cams
        torch.cuda.empty_cache()
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
