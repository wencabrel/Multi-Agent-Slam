"""Export one SNAIL-Radar session (D, R or S: the same 4.6 km route driven three times) as a single-session scene for the 3D viewer.

Two stages, both drawn from the same radar points: "Odometry" places every frame with the radar-inertial odometry (one rigid alignment onto the ground-truth track); "Ground-truth poses" places the
same frames with the ground-truth position and heading.  The second stage is NOT a method result: it shows what the map would be with exact poses, so the drift of the odometry is visible as the distance
between the two.  The sensor yaw offset relative to the ground-truth heading is estimated on the first 300 frames (where the odometry has not drifted yet).

Source: the cached radar-inertial odometry of that session (outputs/p5_snail/cache/snail_<role>_oculii_ro.npz: static radar points, poses, and the ground-truth planar track).  The cache holds no LiDAR points and no
ground-truth height, so the scene has no LiDAR layers; the ground-truth track is drawn as the reference trajectory and scores the odometry.  The odometry is drawn after one rigid alignment onto the ground-truth track,
so over 4.6 km the map is smeared by the odometry drift: that is the real odometry result, not a display choice.

usage: PYTHONPATH=. python scripts/viewer/build_snail.py --repo . --role D --out outputs/viewer/snail_D
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

SENSOR_HEIGHT_M = 1.8  # assumed (display only): the cache has no height reference
BAND = (-1.5, 4.0)


def _load(path: Path, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--role", required=True, choices=["D", "R", "S"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-frame", type=int, default=60)
    ap.add_argument("--max-frames", type=int, default=5000)
    a = ap.parse_args()
    repo = a.repo.resolve()
    bs = _load(Path(__file__).resolve().parent / "build_scene.py", "build_scene")
    kd = _load(repo / "experiments/phase65/killer_demo.py", "killer_demo")
    sd = a.out / "session_day"
    sd.mkdir(parents=True, exist_ok=True)
    c = np.load(repo / f"outputs/p5_snail/cache/snail_{a.role}_oculii_ro.npz", allow_pickle=True)
    t_all, off, gt = c["t"], c["offsets"], c["gt_xy"]
    keep = np.arange(0, len(t_all), max(1, int(np.ceil(len(t_all) / a.max_frames))))
    tt, t0 = t_all[keep], float(t_all[0])
    R, p, gxy = c["R"][keep], c["p"][keep], gt[keep]
    Rc, tc = kd.umeyama2d(p[:, :2], gxy)
    org = gxy.mean(
        0
    )  # the ground-truth track is in UTM metres (millions): shift to the track centre so the GPU keeps its precision
    tc, gxy = tc - org, gxy - org
    pts_all = c["pts"]
    rng = np.random.default_rng(7)
    # yaw of the ground-truth-posed frames: the ground-truth heading plus the sensor mount offset, estimated on the first (undrifted) frames
    hd = np.arctan2(R[:, 1, 0], R[:, 0, 0]) + np.arctan2(Rc[1, 0], Rc[0, 0])
    mount = float(np.median(np.angle(np.exp(1j * (hd[:300] - c["gt_heading"][keep][:300])))))
    yaw_gt = c["gt_heading"][keep] + mount
    pts, pts_gt, birth = [], [], []
    for j, f in enumerate(keep):
        Q = pts_all[off[f] : off[f + 1], :3]
        Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
        if len(Q) > a.per_frame:
            Q = Q[rng.choice(len(Q), a.per_frame, replace=False)]
        if not len(Q):
            continue
        w = Q @ R[j].T + p[j]
        # height above the sensor plane only: the odometry z drifts over 4.6 km, the display is planar
        z = (Q @ R[j].T)[:, 2] + SENSOR_HEIGHT_M
        pts.append(np.c_[kd.apply(Rc, tc, w[:, :2]), z].astype(np.float32))
        cy, sy = np.cos(yaw_gt[j]), np.sin(yaw_gt[j])
        pts_gt.append(
            np.c_[
                np.c_[cy * Q[:, 0] - sy * Q[:, 1], sy * Q[:, 0] + cy * Q[:, 1]] + gxy[j], z
            ].astype(np.float32)
        )
        birth.append(np.full(len(Q), tt[j] - t0, np.float32))
    P = np.concatenate(pts).astype("<f4")
    PG = np.concatenate(pts_gt).astype("<f4")
    n = len(tt)
    traj = np.c_[kd.apply(Rc, tc, p[:, :2]), np.full(n, SENSOR_HEIGHT_M)].astype("<f4")
    traj_gt = np.c_[gxy, np.full(n, SENSOR_HEIGHT_M)].astype("<f4")
    P.tofile(sd / "pts_own.f32")
    traj.tofile(sd / "traj_own.f32")
    bs.heading_from_positions(traj).astype("<f4").tofile(sd / "head_own.f32")
    for k in ("placed", "fused"):
        PG.tofile(sd / f"pts_{k}.f32")
        traj_gt.tofile(sd / f"traj_{k}.f32")
        bs.heading_from_positions(traj_gt).astype("<f4").tofile(sd / f"head_{k}.f32")
    np.concatenate(birth).astype("<f4").tofile(sd / "pts_birth.f32")
    traj_gt.tofile(sd / "traj_ref.f32")
    (tt - t0).astype("<f4").tofile(sd / "frame_t.f32")
    err = np.linalg.norm(traj[:, :2] - gxy, axis=1)
    np.stack([err, np.zeros(n), np.zeros(n)]).astype("<f4").tofile(sd / "err.f32")
    np.zeros((0, 3), "<f4").tofile(sd / "scans.f32")
    np.zeros(0, "<f4").tofile(sd / "scans_t.f32")
    (a.out / "ref_map.f32").write_bytes(b"")
    rmse = round(float(np.sqrt((err**2).mean())), 2)
    lo, hi = gxy.min(0) - 60, gxy.max(0) + 60
    manifest = {
        "scene": f"SNAIL-Radar session {a.role}",
        "single": True,
        "stage_labels": ["Odometry", "Ground-truth poses", ""],
        "default_colour": 2,
        "error_note": "Error is the distance to the ground-truth track after one rigid alignment of the odometry. The ground truth is never used by the odometry.",
        "badge": "Odometry map vs the same radar points placed with ground-truth poses (not a method result)",
        "sessions": [
            {
                "name": f"snail_{a.role}",
                "dir": sd.name,
                "frames": n,
                "points": int(len(P)),
                "scans": 0,
                "scan_points": 1,
                "duration_s": float(tt[-1] - t0),
                "keyframe_t": [],
                "sensor_height_m": SENSOR_HEIGHT_M,
            }
        ],
        "reference_map": {
            "file": "ref_map.f32",
            "points": 0,
            "voxel_m": 0,
            "ground_z": 0.0,
            "bounds": [[lo[0], lo[1], -1.0], [hi[0], hi[1], 8.0]],
        },
        "edges": [],
        "rmse_recomputed_m": {f"snail_{a.role}": {"own": rmse}},
        "conventions": {
            "frame": "ground-truth track frame shifted to the track centre (the UTM origin is subtracted), metres; the odometry is drawn after one rigid alignment onto the ground-truth track",
            "height": f"sensor height assumed {SENSOR_HEIGHT_M} m (display only; no height reference in the cache)",
            "no_lidar": "the cache holds no LiDAR points",
            "sensor_yaw_offset_deg": round(float(np.degrees(mount)), 1),
            "origin_utm_m": org.tolist(),
        },
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest))
    print(
        json.dumps(
            {
                "role": a.role,
                "frames": n,
                "points": int(len(P)),
                "rmse_m": rmse,
                "sensor_yaw_offset_deg": round(float(np.degrees(mount)), 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
