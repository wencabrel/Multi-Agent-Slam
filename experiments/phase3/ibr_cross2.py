"""Phase 3: multi-source cross-session rendering (core/rendering/ibr_multi.py) with render-time pose alignment (core/rendering/pose_align.py).  Target = frames of one session, sources = photographs of ANOTHER session.

For each target frame: the registered pose (Phase 6 fused + optional tilt field) is aligned against the nearest source photograph (PnP on its flow-depth 3-D points); then up to --n-src source photographs around the ALIGNED
pose are chosen, each with its own flow depth (partner frame of the same session) regularised by its ground plane; depths are forward-warped into the target and the colour blended.  A contact sheet is written for EVERY
frame: real | nearest source photo | ours | absolute error, with the PSNR and the fraction of black (not covered) pixels.

usage: PYTHONPATH=. python experiments/phase3/ibr_cross2.py --target loop2 --source loop1 --tilt <npz> --save <dir>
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
from core.rendering.ibr_multi import choose_sources, ground_plane, merge_depths, regularise_depth, render_multi, session_plane  # noqa: E402
from core.rendering.ibr import splat_depth  # noqa: E402
from core.rendering.pose_align import align_pose, refine_by_flow  # noqa: E402

TIME_OFFSET = 0.2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--target", default="loop2")
    ap.add_argument("--source", default="loop1")
    ap.add_argument("--tilt", type=Path, default=None)
    ap.add_argument("--max-dist", type=float, default=4.0)
    ap.add_argument("--max-head", type=float, default=25.0)
    ap.add_argument("--exclude", type=int, default=-1, help="same-session control: do not use sources within this many frames of the target")
    ap.add_argument("--behind", type=float, nargs=2, default=None, help="force one source this many metres behind the target (lo hi)")
    ap.add_argument("--n-src", type=int, default=5)
    ap.add_argument("--mode", default="robust")
    ap.add_argument("--no-plane", action="store_true")
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--refine", type=int, default=0, help="iterations of render -> flow -> pose correction")
    ap.add_argument("--depth-refine", action="store_true")
    ap.add_argument("--rel-range", type=float, default=0.3)
    ap.add_argument("--prior", type=float, default=0.02)
    ap.add_argument("--interp", default="bicubic", choices=["bilinear", "bicubic", "mix"])
    ap.add_argument("--plane-min-z", type=float, default=3.0)
    ap.add_argument("--ground-fill", action=argparse.BooleanOptionalAction, default=True, help="target pixels without depth below the horizon take the road-plane depth instead of 200 m (--no-ground-fill to disable)")
    ap.add_argument("--plane-mode", default="session", choices=["frame", "session"], help="road plane per source frame (noisy) or one plane for the whole source session (median of plausible per-frame fits)")
    ap.add_argument("--flow", default="raft", choices=["dis", "raft"], help="dense optical flow backend for the source depth and the pose refinement")
    ap.add_argument("--two-partners", action=argparse.BooleanOptionalAction, default=True, help="source depth from the frames ahead AND behind, merged (fills what is occluded in one view; --no-two-partners for one)")
    ap.add_argument("--exposure", action="store_true")
    ap.add_argument("--fill", action="store_true")
    ap.add_argument("--dump2", type=Path, default=None, help="training pairs for the learned refinement: render, warped sources, visibility, real frame (uint8)")
    ap.add_argument("--oracle-depth", action="store_true", help="DIAGNOSTIC (cheats): per-pixel depth chosen with the real frame; an upper bound for what better depth could give")
    ap.add_argument("--dump3", type=Path, default=None, help="diagnostics for the blur study (single source): render, real frame, plain source photo, magnification of the warp, splat coverage, depth")
    ap.add_argument("--dump", type=Path, default=None)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    import core.rendering.ibr as ibr_mod

    ibr_mod.DEFAULT_INTERP = a.interp
    import core.rendering.flow_depth as fd_mod

    fd_mod.FLOW_BACKEND = a.flow
    repo = a.repo.resolve()
    rig = CpRig(repo)
    K = rig.K
    Z = np.load(repo / "outputs/phase3/ms/poses.npz")
    mx, my = undistort_maps(K, rig.dist, rig.size)
    hood = np.load(repo / "outputs/phase3/ms/hood_mask_arc.npy")
    keep = ~hood
    hood_t = torch.tensor(hood, device="cuda")
    msk = keep.astype(np.uint8) * 255
    cams = {}
    for n in (a.target, a.source):
        c = mc.load_cache(repo, n)
        R_, p_ = mc.frame_poses(c, Z[f"t_{n}"], Z[f"P0_{n}"], Z[f"F_{n}"], Z[f"C_{n}"])
        at = md.radar_pose_fn(R_, p_, c["t"])
        it = np.load(repo / f"outputs/phase3/ms/{n}/img_t.npy")
        cams[n] = [at(t_ + TIME_OFFSET) @ np.linalg.inv(rig.C) for t_ in it]
        if a.tilt is not None:
            from scipy.spatial.transform import Rotation as Rot

            dl = np.load(a.tilt)[n]
            for k_, c_ in enumerate(cams[n]):
                c_[:3, :3] = Rot.from_rotvec(np.radians(np.r_[dl[k_], 0.0])).as_matrix() @ c_[:3, :3]
    cache_img = {}

    def img(n, i):
        if (n, i) not in cache_img:
            cache_img[(n, i)] = cv2.remap(cv2.imread(str(repo / f"outputs/phase3/ms/{n}/img/{i:05d}.jpg")), mx, my, cv2.INTER_LINEAR)
        return cache_img[(n, i)]

    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    psnr = lambda x, y: float(-10 * np.log10((((x - y) ** 2).mean(2))[keep].mean()))
    cs = np.array([c[:3, 3] for c in cams[a.source]])
    fw = np.array([c[:3, 2] for c in cams[a.source]])
    depth_cache = {}

    sess = {}

    def session_pl():
        if "p" not in sess:
            planes = []
            for j in range(4, len(cs) - 4, 8):
                k = j + 2
                if not (0.4 < np.linalg.norm(cs[k] - cs[j]) < 2.5):
                    continue
                d_, v_ = reference_depth(cams[a.source][j], cams[a.source][k], gray(img(a.source, j)), gray(img(a.source, k)), K)
                p_ = ground_plane(d_, v_ & keep, K, keep)
                if p_ is not None:
                    planes.append(p_)
            sess["p"] = session_plane(planes)
            print(f"session road plane from {len(planes)} fits: n={None if sess['p'] is None else np.round(sess['p'][0], 3)} h={None if sess['p'] is None else round(sess['p'][1], 2)} m", flush=True)
        return sess["p"]

    def source_depth(j):
        """(depth, valid, plane) of source photograph j from the flow to one partner frame of the same session (--two-partners: one on each side, merged), ground-plane regularised"""
        if j in depth_cache:
            return depth_cache[j]
        parts = []
        for k in (j + 2, j - 2, j + 3, j - 3, j + 1, j - 1):
            if not (0 <= k < len(cs) and 0.4 < np.linalg.norm(cs[k] - cs[j]) < 2.5 and fw[k] @ fw[j] > 0.95):
                continue
            if parts and (k - j) * (parts[0][0] - j) > 0:
                continue                                            # a second partner must be on the OTHER side of the photograph
            parts.append((k, float(np.linalg.norm(cs[k] - cs[j]))))
            if not a.two_partners or len(parts) == 2:
                break
        if not parts:
            depth_cache[j] = None
            return None
        ds, vs, bl = [], [], []
        for k, b_ in parts:
            d_, v_ = reference_depth(cams[a.source][j], cams[a.source][k], gray(img(a.source, j)), gray(img(a.source, k)), K)
            ds.append(d_)
            vs.append(v_)
            bl.append(b_)
        d, v = merge_depths(ds, vs, bl) if len(ds) > 1 else (ds[0], vs[0])
        v = v & keep
        pl = None
        if not a.no_plane:
            pl = ground_plane(d, v, K, keep) if a.plane_mode == "frame" else session_pl()
            d, v = regularise_depth(d, v, pl, K, keep, min_z=a.plane_min_z)
        depth_cache[j] = (d, v, pl)
        return depth_cache[j]

    def pick(Tq, i_t, **kw):
        if a.exclude < 0:
            return choose_sources(cams[a.source], Tq, **kw)  # (behind is handled by choose_sources itself)
        allc = choose_sources(cams[a.source], Tq, **{**kw, "n_src": 60, "min_spacing": 0.0})
        allc = [j for j in allc if abs(j - i_t) > a.exclude]
        out = []
        for j in allc:
            if all(np.linalg.norm(cs[j] - cs[k]) >= kw.get("min_spacing", 0.9) for k in out):
                out.append(j)
            if len(out) == kw.get("n_src", 5):
                break
        return out

    rows = []
    for i in range(0, len(cams[a.target]), a.step):
        Tt = cams[a.target][i]
        near = pick(Tt, i, max_dist=a.max_dist + 2, n_src=1)
        if not near or source_depth(near[0]) is None:
            continue
        ja = near[0]
        d_a, v_a, _ = source_depth(ja)
        Ta, n_pnp = align_pose(img(a.target, i), Tt, img(a.source, ja), cams[a.source][ja], d_a, v_a, K, msk)
        if Ta is None:
            continue
        shift = float(np.linalg.norm(Ta[:3, 3] - Tt[:3, 3]))
        idx = [j for j in pick(Ta, i, max_dist=a.max_dist, n_src=a.n_src, max_head_deg=a.max_head, behind=tuple(a.behind) if a.behind else None) if source_depth(j) is not None]
        if len(idx) < 1:
            continue
        srcs = [(cams[a.source][j], img(a.source, j), *source_depth(j)) for j in idx]
        orc = torch.from_numpy(np.ascontiguousarray(img(a.target, i)[..., ::-1])).permute(2, 0, 1).float().cuda() / 255.0 if a.oracle_depth else None
        out, D = render_multi(Ta, srcs, K, (480, 640), hood_t, mode=a.mode, refine=a.depth_refine or a.oracle_depth, oracle_rgb=orc, fill_mask=np.ones_like(keep) if a.fill else None, match_exposure=a.exposure, ground_fill=a.ground_fill, rel_range=a.rel_range, prior=a.prior)
        gt = img(a.target, i).astype(np.float32) / 255
        warps = None
        res_px = []
        for _ in range(a.refine):
            Tn, r1, r0 = refine_by_flow(out, img(a.target, i), D, Ta, K, valid=keep)
            if Tn is None:
                break
            res_px.append(round(r0, 2))
            Ta = Tn
            out, D = render_multi(Ta, srcs, K, (480, 640), hood_t, mode=a.mode, refine=a.depth_refine, fill_mask=np.ones_like(keep) if a.fill else None, match_exposure=a.exposure, ground_fill=a.ground_fill, rel_range=a.rel_range, prior=a.prior)
        cp = min(range(len(idx)), key=lambda q: np.linalg.norm(cams[a.source][idx[q]][:3, 3] - Ta[:3, 3]))
        copy = img(a.source, idx[cp]).astype(np.float32) / 255
        if a.dump3 is not None:
            c0 = idx[0]
            Sc = cams[a.source][c0]
            vv, uu = np.mgrid[0:480, 0:640]
            rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones((480, 640))], -1)
            Xw = (rays * D[..., None]) @ Ta[:3, :3].T + Ta[:3, 3]
            z_src = ((Xw - Sc[:3, 3]) @ Sc[:3, :3])[..., 2]
            dd, vd, _ = source_depth(c0)
            _, cov = splat_depth([(Sc, dd, vd)], Ta, K, (480, 640), return_cover=True)
            a.dump3.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.dump3 / f"f{i:04d}.npz", gt=(gt * 255).astype(np.uint8), render=(np.clip(out, 0, 1) * 255).astype(np.uint8), plain=(img(a.source, c0)).astype(np.uint8), mag=(z_src / np.maximum(D, 1e-3)).astype(np.float16), cover=cov.cpu().numpy(), depth=D.astype(np.float16), dist=float(np.linalg.norm(Sc[:3, 3] - Ta[:3, 3])))
        if a.dump2 is not None:
            _, _, wc, wv = render_multi(Ta, srcs, K, (480, 640), hood_t, mode=a.mode, refine=a.depth_refine, fill_mask=np.ones_like(keep), match_exposure=a.exposure, ground_fill=a.ground_fill, return_warps=True)
            pad = 3 - wc.shape[0]
            wc = np.concatenate([wc, np.zeros((pad,) + wc.shape[1:], wc.dtype)]) if pad > 0 else wc[:3]
            wv = np.concatenate([wv, np.zeros((pad,) + wv.shape[1:], wv.dtype)]) if pad > 0 else wv[:3]
            a.dump2.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.dump2 / f"{a.target}_{a.source}_{i:04d}.npz", gt=(gt * 255).astype(np.uint8), render=(np.clip(out, 0, 1) * 255).astype(np.uint8), warps=(np.clip(wc, 0, 1) * 255).astype(np.uint8), vis=wv.astype(np.uint8), pos=Ta[:3, 3].astype(np.float32), frame=i, session=a.target)
        if a.dump is not None:
            a.dump.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.dump / f"f{i:04d}.npz", gt=gt, ours=out, copy=copy)
        out = np.where(hood[..., None], copy, out)
        holes = float((out.sum(2) == 0)[keep].mean())
        row = {"frame": i, "n_src": len(idx), "pnp": n_pnp, "pose_shift_m": shift, "nearest_m": float(np.linalg.norm(cams[a.source][idx[cp]][:3, 3] - Ta[:3, 3])), "ours": psnr(gt, out), "full_frame": float(-10 * np.log10(((gt - out) ** 2).mean())), "copy": psnr(gt, copy), "holes": holes if not a.fill else float((out.sum(2) == 0)[keep].mean()), "resid_px": res_px}
        rows.append(row)
        if a.save is not None:
            a.save.mkdir(parents=True, exist_ok=True)
            err = np.clip(np.abs(gt - out).mean(2) * 3, 0, 1)
            pic = np.concatenate([gt, copy, out, np.repeat(err[..., None], 3, 2)], 1)
            pic = cv2.resize((pic * 255).astype(np.uint8), (1280, 240))
            for x0, txt in ((6, f"real {a.target} #{i}"), (326, f"nearest src {row['copy']:.1f} dB"), (646, f"ours {row['ours']:.1f} dB, {len(idx)} src, holes {100 * holes:.1f}%"), (966, "abs error x3")):
                cv2.putText(pic, txt, (x0, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imwrite(str(a.save / f"f{i:04d}.jpg"), pic)
    o = np.array([r["ours"] for r in rows])
    c = np.array([r["copy"] for r in rows])
    print(f"   full frame incl. the bonnet (what you see): ours {np.mean([r['full_frame'] for r in rows]):.2f} dB")
    print(f"[{a.mode}, plane={'off' if a.no_plane else 'on'}, n_src<={a.n_src}] {len(rows)} frames: ours {o.mean():.2f} dB | nearest source photo {c.mean():.2f} dB | ours better on {int((o > c).sum())}/{len(rows)} | black fraction {100 * np.mean([r['holes'] for r in rows]):.1f}% | PnP shift median {np.median([r['pose_shift_m'] for r in rows]):.2f} m | nearest source after alignment median {np.median([r['nearest_m'] for r in rows]):.2f} m")
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
