"""Phase 3: the image-based renderer ACROSS sessions.  Target = a frame of one session, sources = two photographs of ANOTHER session picked near the target in the common frame
of the chosen poses (Phase 6 fused, or the consensus placement without drift correction).  The target photograph is only used for the score (and for the independent pose check below).

For each target frame: the source frame a is the nearest camera (< MAX_DIST m, heading within MAX_HEAD deg) of the other session; b is the frame two images further along its pass.  The depth of each
source is triangulated from the flow between them (reference_depth), forward-warped into the target camera (splat_depth) and the colour blended from a and b (blend_at_depth).

Independent check of the cross-session registration (no ground truth exists across sessions on this dataset): the relative pose between the target photograph and source a is estimated from the IMAGES
(ORB matches, essential matrix) and compared with the relative pose the chosen poses imply: rotation difference (deg) and translation-direction difference (deg).

usage: PYTHONPATH=. python experiments/phase3/ibr_cross.py --target loop2 --source loop1 --poses fused [--shift-oracle]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ms_common as mc  # noqa: E402
import ms_dvs as md  # noqa: E402

from core.map_optimizer.geometry import CpRig, undistort_maps  # noqa: E402
from core.rendering.flow_depth import reference_depth  # noqa: E402
from core.rendering.ibr import blend_at_depth, splat_depth  # noqa: E402
from core.rendering.pose_align import align_pose  # noqa: E402

TIME_OFFSET = 0.2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--target", default="loop2")
    ap.add_argument("--source", default="loop1")
    ap.add_argument("--poses", choices=["fused", "naive"], default="fused")
    ap.add_argument("--max-dist", type=float, default=4.0)
    ap.add_argument("--max-head", type=float, default=25.0)
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--shift-oracle", action="store_true")
    ap.add_argument("--tilt", type=Path, default=None, help="npz of per-image world-frame (roll, pitch) corrections in degrees, one array per session")
    ap.add_argument("--align", action="store_true", help="render-time PnP alignment of the target pose against source a (3-D points from its flow depth); the target photograph is used for the alignment, as a camera in service would use its live frame")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    repo = a.repo.resolve()
    rig = CpRig(repo)
    Z = np.load(repo / "outputs/phase3/ms/poses.npz")
    mx, my = undistort_maps(rig.K, rig.dist, rig.size)
    hood = np.load(repo / "outputs/phase3/ms/hood_mask_arc.npy")
    keep = ~hood
    cams, imgs, times = {}, {}, {}
    for n in (a.target, a.source):
        c = mc.load_cache(repo, n)
        Pc = Z[f"F_{n}"] if a.poses == "fused" else Z[f"PB_{n}"]
        Cv = Z[f"C_{n}"] if a.poses == "fused" else None
        R_, p_ = mc.frame_poses(c, Z[f"t_{n}"], Z[f"P0_{n}"], Pc, Cv)
        at = md.radar_pose_fn(R_, p_, c["t"])
        it = np.load(repo / f"outputs/phase3/ms/{n}/img_t.npy")
        cams[n] = [at(t_ + TIME_OFFSET) @ np.linalg.inv(rig.C) for t_ in it]
        if a.tilt is not None:
            from scipy.spatial.transform import Rotation as Rot

            dl = np.load(a.tilt)[n]
            for k_, c_ in enumerate(cams[n]):
                Q = np.eye(4)
                Q[:3, :3] = Rot.from_rotvec(np.radians(np.r_[dl[k_], 0.0])).as_matrix()
                c_[:3, :3] = Q[:3, :3] @ c_[:3, :3]
        imgs[n] = {}
        times[n] = it

    def img(n, i):
        if i not in imgs[n]:
            imgs[n][i] = cv2.remap(cv2.imread(str(repo / f"outputs/phase3/ms/{n}/img/{i:05d}.jpg")), mx, my, cv2.INTER_LINEAR)
        return imgs[n][i]

    T = lambda im: torch.from_numpy(np.ascontiguousarray(im[..., ::-1])).permute(2, 0, 1).float().cuda() / 255.0
    hood_t = torch.tensor(hood, device="cuda")
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    psnr = lambda a_, b_: float(-10 * np.log10((((a_ - b_) ** 2).mean(2))[keep].mean()))
    orb = cv2.ORB_create(4000)
    bfm = cv2.BFMatcher(cv2.NORM_HAMMING)
    msk = keep.astype(np.uint8) * 255

    def img_pose_check(i, j):
        """relative pose target i -> source j from the images; -> (rotation diff deg, translation direction diff deg, inliers) against the chosen poses, or None"""
        ka, da = orb.detectAndCompute(gray(img(a.target, i)), msk)
        kb, db = orb.detectAndCompute(gray(img(a.source, j)), msk)
        if da is None or db is None or len(ka) < 50 or len(kb) < 50:
            return None
        mm = [m for m, n_ in bfm.knnMatch(da, db, k=2) if m.distance < 0.8 * n_.distance]
        if len(mm) < 40:
            return None
        pa = np.float32([ka[m.queryIdx].pt for m in mm])
        pb = np.float32([kb[m.trainIdx].pt for m in mm])
        E, inl = cv2.findEssentialMat(pa, pb, rig.K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3) or inl is None or int(inl.sum()) < 30:
            return None
        _, Ri, ti, _ = cv2.recoverPose(E, pa, pb, rig.K, mask=inl)
        rel = np.linalg.inv(cams[a.source][j]) @ cams[a.target][i]
        dR = np.degrees(np.arccos(np.clip((np.trace(Ri @ rel[:3, :3].T) - 1) / 2, -1, 1)))
        tp = rel[:3, 3] / max(np.linalg.norm(rel[:3, 3]), 1e-9)
        dt = np.degrees(np.arccos(np.clip(float(ti.ravel() @ tp), -1, 1)))
        return float(dR), float(dt), int(inl.sum())

    rows = []
    n_t = len(cams[a.target])
    cs = np.array([c_[:3, 3] for c_ in cams[a.source]])
    fw = np.array([c_[:3, 2] for c_ in cams[a.source]])
    skipped = 0
    for i in range(0, n_t, a.step):
        Tt = cams[a.target][i]
        d = np.linalg.norm(cs - Tt[:3, 3], axis=1)
        cosh = fw @ Tt[:3, 2]
        cand = np.nonzero((d < a.max_dist) & (cosh > np.cos(np.radians(a.max_head))))[0]
        if len(cand) == 0:
            skipped += 1
            continue
        ja = int(cand[np.argmin(d[cand])])
        jb = None
        for cand_b in (ja + 2, ja - 2):
            if 0 <= cand_b < len(cs) and 0.4 < np.linalg.norm(cs[cand_b] - cs[ja]) < 2.5 and fw[cand_b] @ fw[ja] > 0.95:
                jb = cand_b
                break
        if jb is None:
            skipped += 1
            continue
        src = [ja, jb]
        ca, cb = cams[a.source][ja], cams[a.source][jb]
        ia, ib = img(a.source, ja), img(a.source, jb)
        da, va = reference_depth(ca, cb, gray(ia), gray(ib), rig.K)
        db, vb = reference_depth(cb, ca, gray(ib), gray(ia), rig.K)
        n_pnp = 0
        if a.align:
            Ta, n_pnp = align_pose(img(a.target, i), Tt, ia, ca, da, va & keep, rig.K, msk)
            if Ta is not None:
                Tt = Ta
        D = splat_depth([(ca, da, va & keep), (cb, db, vb & keep)], Tt, rig.K, (480, 640))
        out = blend_at_depth(D, Tt, [ca, cb], torch.stack([T(ia), T(ib)]), rig.K, src_masks=hood_t[None].expand(2, -1, -1))
        ours = out.permute(1, 2, 0).cpu().numpy()[..., ::-1]
        gt = img(a.target, i).astype(np.float32) / 255
        row = {"frame": i, "src": src, "dist_m": float(d[ja]), "head_deg": float(np.degrees(np.arccos(np.clip(cosh[ja], -1, 1)))), "pnp_inliers": n_pnp, "ours": psnr(gt, ours), "copy": max(psnr(gt, ia.astype(np.float32) / 255), psnr(gt, ib.astype(np.float32) / 255))}
        chk = img_pose_check(i, ja)
        if chk:
            row["pose_check"] = chk
        if a.shift_oracle:
            best = row["ours"]
            for dx in range(-40, 41, 4):
                for dy in range(-40, 41, 4):
                    best = max(best, psnr(gt, cv2.warpAffine(ours, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 480), borderMode=cv2.BORDER_REFLECT)))
            row["ours_best_shift"] = best
        rows.append(row)
        if a.save is not None and len(rows) <= 6:
            a.save.mkdir(parents=True, exist_ok=True)
            pic = np.concatenate([gt, ia.astype(np.float32) / 255, ours], 1)
            pic = cv2.resize((pic * 255).astype(np.uint8), (960, 240))
            for x0, txt in ((6, f"real {a.target} frame {i}"), (326, f"nearest {a.source} photo {row['copy']:.1f} dB"), (646, f"ours {row['ours']:.1f} dB ({row['dist_m']:.1f} m away)")):
                cv2.putText(pic, txt, (x0, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.imwrite(str(a.save / f"cross_{len(rows)}.jpg"), pic)
    if not rows:
        print("no target frame has sources within the limits")
        return
    ours = np.array([r["ours"] for r in rows])
    copy = np.array([r["copy"] for r in rows])
    dist = np.array([r["dist_m"] for r in rows])
    print(f"[{a.poses} poses] target {a.target}, sources {a.source}: {len(rows)} target frames with sources within {a.max_dist} m / {a.max_head} deg ({skipped} skipped, no such source)")
    print(f"   ours {ours.mean():.2f} dB | copy the nearest source photo {copy.mean():.2f} dB | ours better on {int((ours > copy).sum())}/{len(rows)} | median distance target-source {np.median(dist):.1f} m, heading {np.median([r['head_deg'] for r in rows]):.0f} deg")
    for lo, hi in ((0, 1.5), (1.5, 3.0), (3.0, 99)):
        m = (dist >= lo) & (dist < hi)
        if m.sum():
            print(f"   source {lo:.1f}-{min(hi, 9.9):.1f} m away: {int(m.sum()):3d} frames, ours {ours[m].mean():.2f} dB, copy {copy[m].mean():.2f} dB")
    pc = [r["pose_check"] for r in rows if "pose_check" in r]
    if pc:
        print(f"   registration check from the images ({len(pc)} frames with a reliable match): rotation difference median {np.median([p[0] for p in pc]):.2f} deg, translation-direction difference median {np.median([p[1] for p in pc]):.1f} deg (p90 {np.percentile([p[1] for p in pc], 90):.1f})")
    if a.shift_oracle:
        print(f"   oracle: best global shift of the render would give {np.mean([r['ours_best_shift'] for r in rows]):.2f} dB")
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
