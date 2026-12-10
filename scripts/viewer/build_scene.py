"""Export one two-session scene (day + night) for the 3D viewer, from the REAL pipeline.

It re-runs the final method of experiments/phase65/killer_demo.py (odometry caches -> place retrieval + geometry-only verification -> placement by votes -> drift-field fusion) and writes, per session,
the radar map points at three stages (own odometry frame, rigid placement, drift-field fusion), the trajectories at the same stages, the per-frame error against the LiDAR reference, a live LiDAR scan track and
the place-match edges.  The LiDAR reference map (3D, both sessions in the day world) is written once.  The reference is used for DISPLAY and SCORING only; the method never reads it.

Display conventions (written to manifest.json too):
  * every stage is drawn in the frame of ONE rigid alignment, the one fitted on the fused trajectories of both sessions (so the three stages differ only by what the method does);
  * radar points are the static points with sensor-relative height in DISPLAY_BAND, at most --per-frame random points per frame (the same points at every stage);
  * the height of the radar map above the ground is the sensor height, taken as the median reference height of the session (display only; the odometry is planar).

usage: PYTHONPATH=. python scripts/viewer/build_scene.py --repo . --cache outputs/phase7/regenerate/work/superdr_gyrovel2 --day canteen --night canteen_night --out outputs/viewer/canteen
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

DISPLAY_BAND = (-1.0, 5.0)
SOURCES = ("own", "placed", "fused")


def _load(path: Path, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def heading_from_positions(p: np.ndarray, half: int = 8) -> np.ndarray:
    """travel direction (rad) from the positions; held where the vehicle hardly moves"""
    n = len(p)
    th = np.zeros(n)
    last = 0.0
    for f in range(n):
        d = p[min(n - 1, f + half), :2] - p[max(0, f - half), :2]
        if np.hypot(*d) > 0.15:
            last = float(np.arctan2(d[1], d[0]))
        th[f] = last
    return th


def voxel_keys(X: np.ndarray, v: float) -> np.ndarray:
    k = np.floor(X / v).astype(np.int64)
    return (k[:, 0] + (1 << 20)) | ((k[:, 1] + (1 << 20)) << 21) | ((k[:, 2] + (1 << 20)) << 42)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--day", required=True)
    ap.add_argument("--night", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-frame", type=int, default=60)
    ap.add_argument("--ref-voxel", type=float, default=0.25)
    ap.add_argument(
        "--scan-step",
        type=int,
        default=4,
        help="every n-th LiDAR scan is kept for the live-scan layer",
    )
    ap.add_argument("--scan-points", type=int, default=2500)
    ap.add_argument(
        "--final-json",
        type=Path,
        default=None,
        help="killer_demo result of the same run, for the metrics panel",
    )
    ap.add_argument(
        "--bytes-key",
        default=None,
        help="entry of outputs/phase7/bytes_super4dr.json (default: '<day> day/night')",
    )
    ap.add_argument(
        "--camera-colour",
        action="store_true",
        help="colour every radar point from the RGB camera (needs session_day / session_night camera files from "
        "extract_camera.py already in --out)",
    )
    ap.add_argument(
        "--colours-only",
        action="store_true",
        help="with --camera-colour: only write pts_rgb.u8 of each session and add it to the existing manifest (same "
        "point sampling as the full build, nothing else is rewritten)",
    )
    a = ap.parse_args()
    repo = a.repo.resolve()
    kd = _load(repo / "experiments/phase65/killer_demo.py", "killer_demo")
    a.out.mkdir(parents=True, exist_ok=True)

    SA, SB, Pb, Pf, info = kd.fuse_pair(a.cache, a.day, a.night, accept="multihyp")
    if Pf is None:
        raise SystemExit(f"not fused: {info.get('verdict')}")
    S = [SA, SB]
    names = [a.day, a.night]
    to_day, reg = kd.night_to_day_per_scan(repo, a.night)
    tt = [S[0]["frames"]["t"], S[1]["frames"]["t"]]
    t0 = [float(t[0]) for t in tt]
    ref = [kd.ref_pose_at(repo, a.day, tt[0]), kd.ref_pose_at(repo, a.night, tt[1], to_day)]
    Gs = {
        "own": [np.zeros((len(t), 3)) for t in tt],
        "placed": [kd.frame_transforms(S[i], Pb[i]) for i in range(2)],
        "fused": [kd.frame_transforms(S[i], Pf[i]) for i in range(2)],
    }

    # ---- frame positions at every stage, the common alignment (fitted on the fused trajectories) ----
    pos = {
        k: [
            np.array(
                [
                    kd.place_xy(S[i]["frames"]["p"][f][None, :2], Gs[k][i][f])[0]
                    for f in range(len(tt[i]))
                ]
            )
            for i in range(2)
        ]
        for k in SOURCES
    }
    Rc, tc = kd.umeyama2d(
        np.concatenate(pos["fused"]), np.concatenate([ref[0][:, :2], ref[1][:, :2]])
    )

    # ---- reference heights (display only) ----
    def ref_z(seq, i):
        r = np.load(repo / f"outputs/phase65/ref_{seq}.npz")
        T = r["T"].copy()
        if i == 1:
            T = np.einsum("nij,njk->nik", to_day, T)
        return r["t"], T

    zrefs = [ref_z(a.day, 0), ref_z(a.night, 1)]
    zsens = [float(np.median(z[1][:, 2, 3])) for z in zrefs]
    ref_xyz = [
        np.c_[
            ref[i][:, :2],
            np.interp(
                np.clip(tt[i], zrefs[i][0][0], zrefs[i][0][-1]), zrefs[i][0], zrefs[i][1][:, 2, 3]
            ),
        ]
        for i in range(2)
    ]

    manifest = {
        "scene": f"{a.day} + {a.night}",
        "sessions": [],
        "conventions": {
            "frame": "reference (day LiDAR) world, metres, z up; every stage drawn after ONE rigid alignment fitted on the fused trajectories",
            "display_band_sensor_height_m": DISPLAY_BAND,
            "points_per_frame": a.per_frame,
            "radar_height_above_ground": "sensor height = median reference height of the session (display only)",
            "reference_use": "display and scoring only",
        },
    }
    rng_all = [np.random.default_rng(7), np.random.default_rng(8)]
    err_tables = {}
    for i in range(2):
        sd = a.out / f"session_{'day' if i == 0 else 'night'}"
        sd.mkdir(exist_ok=True)
        fr = S[i]["frames"]
        n = len(fr["R"])
        pts_src = {k: [] for k in SOURCES}
        birth, cols = [], []
        colourer = None
        if a.camera_colour:
            single = _load(Path(__file__).resolve().parent / "build_single.py", "build_single")
            seq_i = a.day if i == 0 else a.night
            r0 = float(np.load(repo / f"data/super4dr_bag/{seq_i}/radar.npz")["stamp"][0])
            colourer = single.make_colourer(repo, sd, t0[i], r0, rig="super4dr")
        for f in range(n):
            Q = fr["pts"][fr["off"][f] : fr["off"][f + 1], :3]
            Q = Q[(Q[:, 2] >= DISPLAY_BAND[0]) & (Q[:, 2] <= DISPLAY_BAND[1])]
            if len(Q) > a.per_frame:
                Q = Q[rng_all[i].choice(len(Q), a.per_frame, replace=False)]
            if not len(Q):
                continue
            w = Q @ fr["R"][f].T + fr["p"][f]
            for k in SOURCES:
                xy = kd.apply(Rc, tc, kd.place_xy(w[:, :2], Gs[k][i][f]))
                pts_src[k].append(np.c_[xy, w[:, 2] + zsens[i]].astype(np.float32))
            birth.append(np.full(len(Q), tt[i][f] - t0[i], np.float32))
            if colourer is not None:
                cols.append(colourer(Q, tt[i][f] - t0[i]))
        if cols:
            np.concatenate(cols).tofile(sd / "pts_rgb.u8")
        if a.colours_only:
            mp = a.out / "manifest.json"
            man = json.loads(mp.read_text())
            man["sessions"][i]["rgb_file"] = "pts_rgb.u8"
            mp.write_text(json.dumps(man))
            if i == 1:
                return  # nothing else of the scene is rewritten
            continue
        for k in SOURCES:
            np.concatenate(pts_src[k]).astype("<f4").tofile(sd / f"pts_{k}.f32")
        np.concatenate(birth).astype("<f4").tofile(sd / "pts_birth.f32")
        npts = int(sum(len(b) for b in birth))
        # trajectories + headings at every stage, reference trajectory
        for k in SOURCES:
            xy = kd.apply(Rc, tc, pos[k][i])
            traj = np.c_[xy, np.full(n, zsens[i])].astype("<f4")
            traj.tofile(sd / f"traj_{k}.f32")
            heading_from_positions(traj).astype("<f4").tofile(sd / f"head_{k}.f32")
        ref_xyz[i].astype("<f4").tofile(sd / "traj_ref.f32")
        (tt[i] - t0[i]).astype("<f4").tofile(sd / "frame_t.f32")
        # error against the reference, as in the ATE table: odometry aligned per session, placed / fused after one joint alignment of the pair
        errs = []
        for k in SOURCES:
            if k == "own":
                R_, t_ = kd.umeyama2d(pos[k][i], ref[i][:, :2])
            else:
                R_, t_ = kd.umeyama2d(
                    np.concatenate(pos[k]), np.concatenate([ref[0][:, :2], ref[1][:, :2]])
                )
            errs.append(np.linalg.norm(kd.apply(R_, t_, pos[k][i]) - ref[i][:, :2], axis=1))
        np.stack(errs).astype("<f4").tofile(sd / "err.f32")
        err_tables[names[i]] = {
            k: round(float(np.sqrt((e**2).mean())), 2) for k, e in zip(SOURCES, errs)
        }
        # live LiDAR scans in the reference world
        z = np.load(repo / f"data/super4dr_bag/{names[i]}/lidar_imu.npz")
        r_t, r_T = zrefs[i]
        rng = np.random.default_rng(3 + i)
        scans, scan_t = [], []
        for f in range(0, len(r_t), a.scan_step):
            X = z["lid_pts"][z["lid_off"][f] : z["lid_off"][f + 1]].astype(np.float64)
            if len(X) < 50:
                continue
            X = X[rng.choice(len(X), a.scan_points, replace=len(X) < a.scan_points)]
            scans.append((X @ r_T[f, :3, :3].T + r_T[f, :3, 3]).astype(np.float32))
            scan_t.append(float(z["lid_stamp"][f] - t0[i]))
        np.stack(scans).astype("<f4").tofile(sd / "scans.f32")
        np.array(scan_t, "<f4").tofile(sd / "scans_t.f32")
        kf_t = [float(x - t0[i]) for x in S[i]["t"]]
        manifest["sessions"].append(
            {
                "name": names[i],
                "dir": sd.name,
                "frames": n,
                "points": npts,
                **({"rgb_file": "pts_rgb.u8"} if cols else {}),
                "scans": len(scans),
                "scan_points": a.scan_points,
                "duration_s": float(tt[i][-1] - t0[i]),
                "keyframe_t": kf_t,
                "sensor_height_m": zsens[i],
            }
        )
        print(
            json.dumps(
                {
                    "session": names[i],
                    "frames": n,
                    "points": npts,
                    "scans": len(scans),
                    "rmse_vs_reference_m": err_tables[names[i]],
                }
            ),
            flush=True,
        )

    # ---- LiDAR reference map (both sessions, day world) ----
    keep = {}
    for i in range(2):
        z = np.load(repo / f"data/super4dr_bag/{names[i]}/lidar_imu.npz")
        r_t, r_T = zrefs[i]
        for f in range(0, len(r_t), 2):
            X = z["lid_pts"][z["lid_off"][f] : z["lid_off"][f + 1]].astype(np.float64)
            W = (X @ r_T[f, :3, :3].T + r_T[f, :3, 3]).astype(np.float32)
            key = voxel_keys(W, a.ref_voxel)
            _, u = np.unique(key, return_index=True)
            for kk, w in zip(key[u], W[u]):
                keep.setdefault(int(kk), w)
    ref_map = np.array(list(keep.values()), np.float32)
    if len(ref_map) > 400000:
        ref_map = ref_map[np.random.default_rng(0).choice(len(ref_map), 400000, replace=False)]
    ref_map.astype("<f4").tofile(a.out / "ref_map.f32")
    ground = float(np.percentile(ref_map[:, 2], 3))
    manifest["reference_map"] = {
        "file": "ref_map.f32",
        "points": int(len(ref_map)),
        "voxel_m": a.ref_voxel,
        "ground_z": ground,
        "bounds": [ref_map.min(0).tolist(), ref_map.max(0).tolist()],
    }

    # ---- place-match edges (owner session, owner keyframe, other session, other keyframe) -> frame indices ----
    def frame_of(s, k):
        return int(np.searchsorted(tt[s], S[s]["t"][k]))

    edges = []
    for o, ko, q, kq in info.get("edge_list", []):
        f = {o: frame_of(o, ko), q: frame_of(q, kq)}
        if len(f) == 2:
            edges.append(
                {
                    "a": f[0],
                    "b": f[1],
                    "ta": float(tt[0][f[0]] - t0[0]),
                    "tb": float(tt[1][f[1]] - t0[1]),
                }
            )
    manifest["edges"] = edges

    # ---- metrics: the scored result of the same run (for the panel) and the recomputed per-session RMSE ----
    final = a.final_json or (
        repo
        / f"outputs/phase7/regenerate/work/final/{a.day}_dn/killer_demo_{a.day}__{a.night}.json"
    )
    if final.exists():
        res = json.loads(final.read_text())
        manifest["metrics"] = {
            "ate_m": res["ate_m"],
            "fscore_per_session": res.get("fscore_per_session"),
            "structure_share_within_1m": res.get("structure_share_within_1m"),
            "info": res["info"],
        }
    manifest["rmse_recomputed_m"] = err_tables
    manifest["placement_support_edges"] = info.get("placement_support_edges")
    bj = repo / "outputs/phase7/bytes_super4dr.json"
    if bj.exists():
        manifest["bytes"] = json.loads(bj.read_text()).get(a.bytes_key or f"{a.day} day/night")
    manifest["night_registration"] = reg
    (a.out / "manifest.json").write_text(json.dumps(manifest))
    print(
        json.dumps(
            {"reference_map_points": int(len(ref_map)), "edges": len(edges), "rmse": err_tables}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
