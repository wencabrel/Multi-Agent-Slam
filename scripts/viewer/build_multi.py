"""Export a THREE-session fusion scene (NTU4DRadLM loop1/2/3 or SNAIL-Radar R/S/D) for the 3D viewer, from the REAL Phase 6 fusion.

It reuses experiments/phase6/figure_real_data.py unchanged: the same session loaders, the same verified place-match edges (cluster/point constraints with contrast >= 3 and agreement >= 4), the same placement by consensus
(core.consensus.placement.place_sessions) and the same drift-field fusion (optimise_fields).  The fusion works on keyframe poses; every radar frame gets the SE(2) correction G_k = P_fused o P_odometry^-1 interpolated
to its time (as ensemble_eval.chunk_points does), so the radar points of every frame can be drawn at the three stages: own odometry frame / rigid placement / fused.

Display conventions: one rigid alignment, fitted on the fused keyframe positions of all three sessions against the reference, draws all three stages; the reference is the dataset's ground-truth track (never used by the
method, only drawn and scored); the error series use the per-source alignments of the figure (each odometry aligned to its own reference, placement and fused after one joint alignment each).  The sensor height is
assumed (1.8 m, display only: the odometry is planar).  The datasets carry no LiDAR points here, so the scene has no LiDAR layers and no camera.

usage: PYTHONPATH=. python scripts/viewer/build_multi.py --repo . --dataset ntu --ntu-payload <dir> --out outputs/viewer/ntu_loops
       PYTHONPATH=. python scripts/viewer/build_multi.py --repo . --dataset snail --snail <dir> --out outputs/viewer/snail_RSD
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

SENSOR_HEIGHT_M = 1.8
BAND = (-1.5, 4.0)
SOURCES = ("own", "placed", "fused")
MAX_EDGES_SHOWN = 150


def _load(path: Path, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--dataset", choices=["ntu", "snail"], required=True)
    ap.add_argument("--ntu-payload", type=Path)
    ap.add_argument("--snail", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-frame", type=int, default=60)
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument(
        "--backend",
        choices=("se2", "heading_scale"),
        default="heading_scale",
        help="heading_scale (default) = heading-bias + per-knot scale field (Table 5b of the paper); se2 = earlier Phase-6 SE(2) drift field, kept for the ablation in Table 5b",
    )
    ap.add_argument("--hs-spacing", type=int, default=50)
    ap.add_argument(
        "--hs-rate-prior",
        type=float,
        default=None,
        help="rad/s per knot-step; default 3e-4 for NTU, 1e-3 for SNAIL",
    )
    ap.add_argument("--hs-scale-prior", type=float, default=0.3)
    ap.add_argument(
        "--hs-scale-rate-prior",
        type=float,
        default=None,
        help="per knot-step; default 1e-3 for NTU, 3e-2 for SNAIL",
    )
    ap.add_argument(
        "--camera-colour",
        action="store_true",
        help="ntu only: colour the radar points from the RGB camera (needs outputs/viewer/ntu_<loop>/session_day camera files)",
    )
    a = ap.parse_args()
    repo = a.repo.resolve()
    from core.consensus.trajectory_pgo import compose, inverse

    fig = _load(repo / "experiments/phase6/figure_real_data.py", "figure_real_data")
    ee = fig.ee
    bs = _load(Path(__file__).resolve().parent / "build_scene.py", "build_scene")
    single = _load(Path(__file__).resolve().parent / "build_single.py", "build_single")
    if a.dataset == "ntu":
        names, P, ref, edges, tkf, caches = ee.load_ntu(repo, a.ntu_payload)
        title = "NTU4DRadLM loop1 + loop2 + loop3"
    else:
        names, P, ref, edges, tkf, caches = ee.load_snail(a.snail, repo)
        title = "SNAIL-Radar R + S + D"
    ns = len(names)
    Pb, F = fig.fuse(P, edges)
    if a.backend == "heading_scale":
        # replace the SE(2) drift-field fused poses with the heading-bias + per-knot scale field (Table 5b of the paper)
        from core.consensus.heading_field import optimise_heading

        rr = (
            a.hs_rate_prior
            if a.hs_rate_prior is not None
            else (3e-4 if a.dataset == "ntu" else 1e-3)
        )
        sr = (
            a.hs_scale_rate_prior
            if a.hs_scale_rate_prior is not None
            else (1e-3 if a.dataset == "ntu" else 3e-2)
        )
        # recover the rigid placement (dx, dy, dth) per session as the SE(2) between odometry and Pb
        pl_init = []
        for p0, pb in zip(P, Pb):
            A = p0[:, :2] - p0[0, :2]
            B = pb[:, :2] - pb[0, :2]
            U, _, Vt = np.linalg.svd(A.T @ B)
            R2 = Vt.T @ U.T
            if np.linalg.det(R2) < 0:
                Vt[-1] *= -1
                R2 = Vt.T @ U.T
            dth = float(np.arctan2(R2[1, 0], R2[0, 0]))
            c, s = np.cos(dth), np.sin(dth)
            dx = pb[0, 0] - (c * p0[0, 0] - s * p0[0, 1])
            dy = pb[0, 1] - (s * p0[0, 0] + c * p0[0, 1])
            pl_init.append((dx, dy, dth))
        E = [ee.Edge(e[0], e[1], e[2], e[3], e[4], *ee.INTER) for e in edges]
        F = optimise_heading(
            P,
            E,
            a.hs_spacing,
            times=tkf,
            placement_init=pl_init,
            rate_prior=(rr,),
            scale_prior=(a.hs_scale_prior,),
            scale_rate_prior=(sr,),
        )
        print(
            f"backend=heading_scale sp={a.hs_spacing} rr={rr} sc={a.hs_scale_prior} sr={sr}",
            flush=True,
        )
    a.out.mkdir(parents=True, exist_ok=True)

    # ---- alignments (keyframe level): joint on the fused poses for the drawing; the per-source ones for the error tables ----
    refc = np.concatenate(ref)
    org = refc.mean(0)
    Rc, tc = ee.rigid2(np.concatenate([f[:, :2] for f in F]), refc)
    joint = {
        k: ee.rigid2(np.concatenate([x[:, :2] for x in X]), refc)
        for k, X in (("placed", Pb), ("fused", F))
    }
    own = [ee.rigid2(P[i][:, :2], ref[i]) for i in range(ns)]

    def rmse(x, r):
        return float(np.sqrt(np.mean(np.sum((x - r) ** 2, axis=1))))

    ate = {
        "odometry (each session aligned to its own reference)": {
            names[i]: round(rmse(P[i][:, :2] @ own[i][0].T + own[i][1], ref[i]), 2)
            for i in range(ns)
        },
        "placement (one joint alignment)": {
            names[i]: round(
                rmse(Pb[i][:, :2] @ joint["placed"][0].T + joint["placed"][1], ref[i]), 2
            )
            for i in range(ns)
        },
        "fused (one joint alignment)": {
            names[i]: round(rmse(F[i][:, :2] @ joint["fused"][0].T + joint["fused"][1], ref[i]), 2)
            for i in range(ns)
        },
    }
    union = {
        k: round(rmse(np.concatenate([x[:, :2] for x in X]) @ joint[k][0].T + joint[k][1], refc), 1)
        for k, X in (("placed", Pb), ("fused", F))
    }
    print(json.dumps({"dataset": a.dataset, "union_ate_m": union, "per_session": ate}), flush=True)

    manifest = {
        "scene": title,
        "sessions": [],
        **({} if a.camera_colour else {"no_camera": True}),
        "no_fscore": True,
        "conventions": {
            "frame": "reference (ground-truth) track frame, metres, shifted to the track centre; every stage drawn after ONE rigid alignment fitted on the fused keyframe positions",
            "display_band_sensor_height_m": BAND,
            "points_per_frame": a.per_frame,
            "radar_height_above_ground": f"sensor height assumed {SENSOR_HEIGHT_M} m (display only)",
            "reference_use": "display and scoring only",
            "fusion": "experiments/phase6 (verified place-match edges, consensus placement, drift-field fusion), unchanged",
        },
        "metrics": {"ate_m": ate, "union_ate_m": union},
        "sensor_note": "radar only: no LiDAR points in these sessions",
    }
    rng = np.random.default_rng(7)
    t0s, frames_t = [], []
    for i in range(ns):
        sd = a.out / f"session_{i}"
        sd.mkdir(exist_ok=True)
        z = np.load(caches[i], allow_pickle=True)
        t_all, off, Rf, pf, pts_all = z["t"], z["offsets"], z["R"], z["p"], z["pts"]
        keep = np.arange(0, len(t_all), a.frame_step)
        tt, t0 = t_all[keep], float(t_all[0])
        n = len(keep)
        # per-frame SE(2) corrections of the two stages
        G = {}
        for k, Pk in (("placed", Pb[i]), ("fused", F[i])):
            Gk = np.array([compose(Pk[j], inverse(P[i][j])) for j in range(len(Pk))])
            Gk[:, 2] = np.unwrap(Gk[:, 2])
            G[k] = np.stack([np.interp(tt, tkf[i], Gk[:, c]) for c in range(3)], 1)
        G["own"] = np.zeros((n, 3))

        def place(xy, g):
            c, s = np.cos(g[2]), np.sin(g[2])
            return np.stack(
                [c * xy[:, 0] - s * xy[:, 1] + g[0], s * xy[:, 0] + c * xy[:, 1] + g[1]], 1
            )

        pos = {
            k: np.array([place(pf[keep[j] : keep[j] + 1, :2], G[k][j])[0] for j in range(n)])
            for k in SOURCES
        }
        pts = {k: [] for k in SOURCES}
        birth, cols = [], []
        colourer = None
        if a.camera_colour:
            radar_t0 = float(
                np.load(repo / f"data/super4dr_bag/ntu_{names[i]}/radar.npz")["stamp"][0]
            )
            colourer = single.make_colourer(
                repo, a.out.parent / f"ntu_{names[i]}" / "session_day", t0, radar_t0, hood_frac=0.72
            )
        for j, f in enumerate(keep):
            Q = pts_all[off[f] : off[f + 1], :3]
            Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
            if len(Q) > a.per_frame:
                Q = Q[rng.choice(len(Q), a.per_frame, replace=False)]
            if not len(Q):
                continue
            w = Q @ Rf[f].T + pf[f]
            zz = (Q @ Rf[f].T)[:, 2] + SENSOR_HEIGHT_M
            for k in SOURCES:
                xy = place(w[:, :2], G[k][j]) @ Rc.T + tc - org
                pts[k].append(np.c_[xy, zz].astype(np.float32))
            birth.append(np.full(len(Q), tt[j] - t0, np.float32))
            if colourer is not None:
                cols.append(colourer(Q, tt[j] - t0))
        for k in SOURCES:
            np.concatenate(pts[k]).astype("<f4").tofile(sd / f"pts_{k}.f32")
        np.concatenate(birth).astype("<f4").tofile(sd / "pts_birth.f32")
        if cols:
            np.concatenate(cols).tofile(sd / "pts_rgb.u8")
        npts = int(sum(len(b) for b in birth))
        for k in SOURCES:
            traj = np.c_[pos[k] @ Rc.T + tc - org, np.full(n, SENSOR_HEIGHT_M)].astype("<f4")
            traj.tofile(sd / f"traj_{k}.f32")
            bs.heading_from_positions(traj).astype("<f4").tofile(sd / f"head_{k}.f32")
        ref_f = np.stack([np.interp(tt, tkf[i], ref[i][:, c]) for c in range(2)], 1)
        np.c_[ref_f - org, np.full(n, SENSOR_HEIGHT_M)].astype("<f4").tofile(sd / "traj_ref.f32")
        (tt - t0).astype("<f4").tofile(sd / "frame_t.f32")
        errs = []
        for k in SOURCES:
            R_, t_ = own[i] if k == "own" else joint[k]
            errs.append(np.linalg.norm(pos[k] @ R_.T + t_ - ref_f, axis=1))
        np.stack(errs).astype("<f4").tofile(sd / "err.f32")
        np.zeros((0, 3), "<f4").tofile(sd / "scans.f32")
        np.zeros(0, "<f4").tofile(sd / "scans_t.f32")
        manifest["sessions"].append(
            {
                "name": names[i],
                "dir": sd.name,
                "frames": n,
                "points": npts,
                **({"rgb_file": "pts_rgb.u8"} if cols else {}),
                "scans": 0,
                "scan_points": 1,
                "duration_s": float(tt[-1] - t0),
                "keyframe_t": [float(x - t0) for x in tkf[i]],
                "sensor_height_m": SENSOR_HEIGHT_M,
            }
        )
        t0s.append(t0)
        frames_t.append(tt)
        print(json.dumps({"session": names[i], "frames": n, "points": npts}), flush=True)

    # ---- place-match edges (session ib keyframe k <-> session ia keyframe q), a thinned sample is drawn ----
    def frame_of(s, kf):
        return int(np.clip(np.searchsorted(frames_t[s], tkf[s][kf]), 0, len(frames_t[s]) - 1))

    allE = [e for e in edges if e[0] != e[2]]
    step = max(1, len(allE) // MAX_EDGES_SHOWN)
    shown = []
    for ib, k, ia, q, _z in allE[::step]:
        shown.append(
            {
                "sa": int(ib),
                "a": frame_of(ib, k),
                "ta": float(frames_t[ib][frame_of(ib, k)] - t0s[ib]),
                "sb": int(ia),
                "b": frame_of(ia, q),
                "tb": float(frames_t[ia][frame_of(ia, q)] - t0s[ia]),
            }
        )
    manifest["edges"] = shown
    manifest["edges_total"] = len(allE)
    lo, hi = (refc - org).min(0) - 60, (refc - org).max(0) + 60
    (a.out / "ref_map.f32").write_bytes(b"")
    manifest["reference_map"] = {
        "file": "ref_map.f32",
        "points": 0,
        "voxel_m": 0,
        "ground_z": 0.0,
        "bounds": [[lo[0], lo[1], -1.0], [hi[0], hi[1], 8.0]],
    }
    manifest["rmse_recomputed_m"] = {
        names[i]: {
            k: round(
                float(
                    np.sqrt(
                        (
                            np.fromfile(a.out / f"session_{i}/err.f32", "<f4").reshape(3, -1)[j]
                            ** 2
                        ).mean()
                    )
                ),
                2,
            )
            for j, k in enumerate(SOURCES)
        }
        for i in range(ns)
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest))
    print(json.dumps({"edges_shown": len(shown), "edges_total": len(allE)}), flush=True)


if __name__ == "__main__":
    main()
