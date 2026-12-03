"""Phase 3: the plane-sweep image-based renderer (core/rendering/ibr.py) on real NTU loop2 views, against the image-space baselines on the SAME held-out frames.

For a held-out frame i and a gap g, the sources are the real frames i-g and i+g (one on each side; frames closer than g are not used); the depth of the target view is triangulated
from the dense flow between the two sources (core/rendering/flow_depth.py), the colour is blended from the same two sources (core/rendering/ibr.py); the target photo is only used for the score.
Baselines on the same frames: copy the nearest source photo; optical-flow interpolation between frames i-g and i+g (DIS flow, warped to the middle, blended).
Poses: loop2 ground truth (gt_odom) interpolated at the image time + 0.2 s (camera clock offset), camera from radar via calib_radar_to_rgb.  Bonnet pixels are excluded from the score and
never used from a source.

usage: PYTHONPATH=. python experiments/phase3/ibr_eval.py --gaps 1 2 4 8 [--save outputs/phase3/ms/ibr]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ms_common as mc  # noqa: E402
import ms_dvs as md  # noqa: E402

from core.map_optimizer.geometry import CpRig, undistort_maps  # noqa: E402
from core.rendering.flow_depth import triangulated_depth  # noqa: E402
from core.rendering.ibr import blend_at_depth  # noqa: E402

TIME_OFFSET = 0.2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--session", default="loop2")
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--poses", choices=["gt", "odometry", "fused"], default="gt", help="camera poses of the sources and of the target: ground truth, the radar-inertial odometry, or the Phase 6 fused (drift field + vertical) poses")
    ap.add_argument("--interp", default="bicubic", choices=["bilinear", "bicubic"])
    ap.add_argument("--time-offset", type=float, default=None, help="camera clock offset in s (default: the module constant)")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    global TIME_OFFSET
    if a.time_offset is not None:
        TIME_OFFSET = a.time_offset
    repo = a.repo.resolve()
    n = a.session
    rig = CpRig(repo)
    grig = CpRig(repo, n)
    c = mc.load_cache(repo, n)
    Rg, pg = c["R"].astype(float).copy(), c["p"].astype(float).copy()
    for f, tt in enumerate(c["t"]):
        W_ = grig.world_radar(tt)
        if W_ is not None:
            Rg[f], pg[f] = W_[:3, :3], W_[:3, 3]
    if a.poses == "gt":
        R_, p_ = Rg, pg
    elif a.poses == "odometry":
        R_, p_ = c["R"].astype(float), c["p"].astype(float)
    else:
        Z = np.load(repo / "outputs/phase3/ms/poses.npz")
        R_, p_ = mc.frame_poses(c, Z[f"t_{n}"], Z[f"P0_{n}"], Z[f"F_{n}"], Z[f"C_{n}"])
    at = md.radar_pose_fn(R_, p_, c["t"])
    at_gt = md.radar_pose_fn(Rg, pg, c["t"])
    it = np.load(repo / f"outputs/phase3/ms/{n}/img_t.npy")
    mx, my = undistort_maps(rig.K, rig.dist, rig.size)
    hood = np.load(repo / "outputs/phase3/ms/hood_mask_arc.npy")
    keep = ~hood
    N = len(it)
    imgs = [cv2.remap(cv2.imread(str(repo / f"outputs/phase3/ms/{n}/img/{i:05d}.jpg")), mx, my, cv2.INTER_LINEAR) for i in range(N)]
    cams = [at(t_ + TIME_OFFSET) @ np.linalg.inv(rig.C) for t_ in it]
    cams_gt = [at_gt(t_ + TIME_OFFSET) @ np.linalg.inv(rig.C) for t_ in it]
    T = lambda im: torch.from_numpy(np.ascontiguousarray(im[..., ::-1])).permute(2, 0, 1).float().cuda() / 255.0
    hood_t = torch.tensor(hood, device="cuda")
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gx, gy = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))

    def psnr(a_, b_):
        return float(-10 * np.log10((((a_ - b_) ** 2).mean(2))[keep].mean()))

    def interp(i0, i1):
        a_, b_ = imgs[i0], imgs[i1]
        f = dis.calc(cv2.cvtColor(a_, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b_, cv2.COLOR_BGR2GRAY), None)
        r = dis.calc(cv2.cvtColor(b_, cv2.COLOR_BGR2GRAY), cv2.cvtColor(a_, cv2.COLOR_BGR2GRAY), None)
        af, bf = a_.astype(np.float32) / 255, b_.astype(np.float32) / 255
        wa = cv2.remap(af, gx + 0.5 * r[..., 0], gy + 0.5 * r[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        wb = cv2.remap(bf, gx + 0.5 * f[..., 0], gy + 0.5 * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return np.clip(0.5 * (wa + wb), 0, 1)

    results = {}
    for g in a.gaps:
        held = [i for i in range(g + 2, N - g - 1, max(8, 2 * g + 2))][:30]
        rows = []
        t0 = time.time()
        for k, i in enumerate(held):
            src = [i - g, i + g]
            gray = lambda im_: cv2.cvtColor(im_, cv2.COLOR_BGR2GRAY)
            depth = torch.tensor(triangulated_depth(cams[i], cams[src[0]], cams[src[1]], gray(imgs[src[0]]), gray(imgs[src[1]]), rig.K), device="cuda")
            img = blend_at_depth(depth, cams[i], [cams[s_] for s_ in src], torch.stack([T(imgs[s_]) for s_ in src]), rig.K, src_masks=hood_t[None].expand(len(src), -1, -1), interp=a.interp)
            ours = img.permute(1, 2, 0).cpu().numpy()[..., ::-1]
            gt = imgs[i].astype(np.float32) / 255
            itp = interp(i - g, i + g)
            near = max(psnr(gt, imgs[i - g].astype(np.float32) / 255), psnr(gt, imgs[i + g].astype(np.float32) / 255))
            rel = lambda cs, x, y: np.linalg.inv(cs[x]) @ cs[y]
            dT = np.linalg.inv(rel(cams_gt, src[0], i)) @ rel(cams, src[0], i)                     # error of the target pose relative to source 0, in the target frame
            dB = np.linalg.inv(rel(cams_gt, src[0], src[1])) @ rel(cams, src[0], src[1])           # error of the source pair baseline
            ang = lambda M: float(np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1))))
            rows.append({"frame": i, "ours": psnr(gt, ours), "interp": psnr(gt, itp), "copy": near, "t_err_m": float(np.linalg.norm(dT[:3, 3])), "r_err_deg": ang(dT), "base_err_m": float(np.linalg.norm(dB[:3, 3])), "base_err_deg": ang(dB)})
            if a.save is not None and k < 4:
                a.save.mkdir(parents=True, exist_ok=True)
                row = np.concatenate([gt, itp, ours], 1)
                row = cv2.resize((row * 255).astype(np.uint8), (960, 240))
                for x0, txt in ((6, f"real (frame {i})"), (326, f"flow interpolation {rows[-1]['interp']:.1f} dB"), (646, f"ours (IBR) {rows[-1]['ours']:.1f} dB")):
                    cv2.putText(row, txt, (x0, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.imwrite(str(a.save / f"g{g}_{k}.jpg"), row)
        m = {key: float(np.mean([r[key] for r in rows])) for key in ("ours", "interp", "copy")}
        wins = int(sum(r["ours"] > r["interp"] for r in rows))
        pe = f" | pose error vs ground truth: target {np.median([r['t_err_m'] for r in rows]) * 100:.0f} cm / {np.median([r['r_err_deg'] for r in rows]):.2f} deg, source baseline {np.median([r['base_err_m'] for r in rows]) * 100:.0f} cm / {np.median([r['base_err_deg'] for r in rows]):.2f} deg"
        print(f"[{a.poses} poses] gap {g} ({0.4 * g:.1f} m each side), {len(rows)} frames: ours (flow-depth IBR) {m['ours']:.2f} | flow interpolation {m['interp']:.2f} | copy nearest {m['copy']:.2f} dB | ours better on {wins}/{len(rows)} frames{pe}", flush=True)
        results[g] = {"mean": m, "rows": rows}
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
