"""Export ONE recording as a single-session scene for the 3D viewer (no second session, so no place matches and no fusion).

For the sequences that have no partner session (the other Super4DR runs and the NTU4DRadLM sequences converted to the same format).  It reads the radar-inertial odometry poses of the recording
(outputs/phase65/rio_<seq>_gyrobias.npz), the static radar points (Doppler inliers), and the LiDAR reference trajectory and scans for DISPLAY and SCORING only.  Same file layout as build_scene.py with one
session; the three stages are identical (nothing is placed or fused), the odometry is drawn after one rigid alignment onto the reference.

usage: PYTHONPATH=. python scripts/viewer/build_single.py --repo . --seq gym --out outputs/viewer/gym
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


def _load(path: Path, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


# Super4DR RGB camera (the bags carry no calibration; the authors have not published it). Estimated from the
# rig's own motion: the camera's frame-to-frame rotation and travel direction (ORB + essential matrix) against the
# LiDAR reference poses, rotation and focal length fitted jointly on building1, canteen, library and gym (three of
# the four agree within 2.4 deg). Rotation maps the canonical radar / LiDAR frame (x forward, y left, z up) to the
# camera frame (x right, y down, z forward); translation is taken as zero; the lens is taken as a pinhole.
SUPER4DR_CAM_R = [[-0.0101, -0.9999, 0.0077], [0.0076, -0.0078, -0.9999], [0.9999, -0.01, 0.0077]]
SUPER4DR_CAM_F = 620.0  # pixels at 640 x 480, principal point at the image centre


# SNAIL-Radar: ZED2i left camera, GRAYSCALE only (the bags carry image_raw_gray, no colour). Intrinsics are the bag's
# camera_info (1280 x 720; the raw image shows little distortion, so a pinhole model is used). The rotation from the
# radar frame (x forward, y left, z up) to the camera frame is the nominal forward-facing one corrected by the rotation
# fitted between the ZED odometry and the radar-inertial odometry over 1 s windows (yaw -0.9, pitch 1.3, roll -0.6
# deg on session D) and checked by projecting the bag's own LiDAR into the image; translation taken as zero.
SNAIL_CAM_K = [[533.04, 0, 659.02], [0, 533.605, 364.98], [0, 0, 1.0]]
SNAIL_CAM_R = [
    [0.0159, -0.9998, -0.0105],
    [0.0225, 0.0108, -0.9997],
    [0.9996, 0.0157, 0.0227],
]
SNAIL_HOOD_FRAC = 0.80  # the car bonnet fills the bottom of the image


def make_colourer(repo, session_dir, t0, radar_t0, hood_frac=None, rig="ntu"):
    """returns f(Q, t) -> uint8 [n, 4]: the RGB camera colour of radar points Q (radar frame) at session time t.
    Alpha 255 where the point falls inside the image, 0 elsewhere. Calibration: NTU4DRadLM radar-to-RGB and camera
    intrinsics (rig "ntu"), or the motion-based Super4DR estimate above (rig "super4dr").
    """
    import cv2

    def kv(path):
        return {
            ln.split(":")[0].strip(): np.array(ln.split(":", 1)[1].split(), float)
            for ln in Path(path).read_text().splitlines()
            if ":" in ln and not ln.startswith("#")
        }

    base_w = 640.0
    if rig == "snail":
        Rc, tc = np.array(SNAIL_CAM_R), np.zeros(3)
        K, dist, base_w = np.array(SNAIL_CAM_K), np.zeros(5), 1280.0
        hood_frac = SNAIL_HOOD_FRAC
    elif rig == "super4dr":
        Rc, tc = np.array(SUPER4DR_CAM_R), np.zeros(3)
        K = np.array([[SUPER4DR_CAM_F, 0, 320], [0, SUPER4DR_CAM_F, 240], [0, 0, 1.0]])
        dist = np.zeros(5)
    else:
        cal = repo / "data/ntu4dradlm/calib"
        v, c = kv(cal / "calib_radar_to_rgb.txt"), kv(cal / "calib_cam_rgb.txt")
        Rc, tc = v["R"].reshape(3, 3), v["T"]
        K, dist = c["K_00"].reshape(3, 3), c["D_00"][:5]
    idx = json.loads((session_dir / "cam_index.json").read_text())["streams"]["color"]
    ct = np.array(idx["t"])
    buf = (session_dir / "cam_color.bin").read_bytes()
    cache = {}

    def colour(Q, t):
        j = int(np.argmin(np.abs(ct - (t + t0 - radar_t0))))
        if j not in cache:
            cache.clear()
            im = cv2.imdecode(
                np.frombuffer(buf[idx["off"][j] : idx["off"][j] + idx["len"][j]], np.uint8), 1
            )
            # median over a 7x7 patch: a radar point is a ~1 m blob, not a pixel, and one pixel is mostly speckle
            cache[j] = cv2.medianBlur(im, 7)
        img = cache[j]
        h, w = img.shape[:2]
        sc = w / base_w
        pc = Q @ Rc.T + tc
        out = np.zeros((len(Q), 4), np.uint8)
        ok = pc[:, 2] > 0.5
        if not ok.any():
            return out
        uv, _ = cv2.projectPoints(pc[ok], np.zeros(3), np.zeros(3), K, dist)
        u, vv = np.round(uv[:, 0, 0] * sc).astype(int), np.round(uv[:, 0, 1] * sc).astype(int)
        inside = (
            (u >= 0) & (u < w) & (vv >= 0) & (vv < h * (hood_frac or 1.0))
        )  # below hood_frac: the car bonnet
        idx_ok = np.where(ok)[0][inside]
        out[idx_ok, :3] = img[vv[inside], u[inside]][:, ::-1]
        out[idx_ok, 3] = 255
        return out

    return colour


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-frame", type=int, default=60)
    ap.add_argument("--ref-voxel", type=float, default=0.25)
    ap.add_argument(
        "--ref-cap",
        type=int,
        default=400000,
        help="most LiDAR map points kept (random subset above this)",
    )
    ap.add_argument("--scan-step", type=int, default=4)
    ap.add_argument("--scan-points", type=int, default=2500)
    ap.add_argument(
        "--max-frames", type=int, default=6000, help="frames are thinned to at most this many"
    )
    ap.add_argument(
        "--camera-colour",
        action="store_true",
        help="NTU4DRadLM sequences: colour every radar point from the RGB camera "
        "(needs session_day/cam_index.json and cam_color.bin from extract_camera.py)",
    )
    ap.add_argument(
        "--no-lidar",
        action="store_true",
        help="ignore the LiDAR scans even if the recording has them (radar-only scene)",
    )
    ap.add_argument(
        "--hide-radar-map",
        action="store_true",
        help="start the dashboard with the radar cloud switched off (the coloured LiDAR map is shown instead)",
    )
    a = ap.parse_args()
    repo = a.repo.resolve()
    bs = _load(Path(__file__).resolve().parent / "build_scene.py", "build_scene")
    DISPLAY_BAND, SOURCES, heading_from_positions, voxel_keys = (
        bs.DISPLAY_BAND,
        bs.SOURCES,
        bs.heading_from_positions,
        bs.voxel_keys,
    )
    kd = _load(repo / "experiments/phase65/killer_demo.py", "killer_demo")
    rio = _load(repo / "experiments/phase65/radar_inertial_odometry.py", "rio")
    a.out.mkdir(parents=True, exist_ok=True)
    sd = a.out / "session_day"
    sd.mkdir(exist_ok=True)

    radar = np.load(repo / f"data/super4dr_bag/{a.seq}/radar.npz", allow_pickle=True)
    odo = np.load(repo / f"outputs/phase65/rio_{a.seq}_gyrobias.npz")
    t_all = radar["stamp"]
    if len(t_all) != len(odo["t"]) or np.abs(t_all - odo["t"]).max() > 1e-6:
        raise SystemExit("radar and odometry time stamps differ")
    static: list = []
    rio.ego_velocities(radar, static)
    keep_f = np.arange(0, len(t_all), max(1, int(np.ceil(len(t_all) / a.max_frames))))
    tt = t_all[keep_f]
    t0 = float(tt[0])
    T = odo["T"][keep_f]
    R, p = T[:, :3, :3], T[:, :3, 3]
    ref = kd.ref_pose_at(repo, a.seq, tt)
    rz = np.load(repo / f"outputs/phase65/ref_{a.seq}.npz")
    r_t, r_T = rz["t"], rz["T"]
    zsens = float(np.median(r_T[:, 2, 3]))
    Rc, tc = kd.umeyama2d(p[:, :2], ref[:, :2])

    rng = np.random.default_rng(7)
    pts, birth, cols = [], [], []
    colourer = (
        make_colourer(
            repo,
            a.out / "session_day",
            t0,
            float(t_all[0]),
            hood_frac=0.72 if a.seq.startswith("ntu_loop") else None,
            rig="ntu" if a.seq.startswith("ntu") else "super4dr",
        )
        if a.camera_colour
        else None
    )
    for j, f in enumerate(keep_f):
        Q = static[f]
        Q = Q[(Q[:, 2] >= DISPLAY_BAND[0]) & (Q[:, 2] <= DISPLAY_BAND[1])]
        if len(Q) > a.per_frame:
            Q = Q[rng.choice(len(Q), a.per_frame, replace=False)]
        if not len(Q):
            continue
        if colourer is not None:
            cols.append(colourer(Q, tt[j] - t0))
        w = Q @ R[j].T + p[j]
        # height above the sensor from the attitude only: the odometry's own vertical position drifts
        # (up to ~15 m over 16 min on ntu_nyl), which sank the map below the ground while the
        # trajectory is drawn at the sensor height
        zz = (Q @ R[j].T)[:, 2] + zsens
        pts.append(np.c_[kd.apply(Rc, tc, w[:, :2]), zz].astype(np.float32))
        birth.append(np.full(len(Q), tt[j] - t0, np.float32))
    P = np.concatenate(pts).astype("<f4")
    for k in SOURCES:
        P.tofile(sd / f"pts_{k}.f32")
    np.concatenate(birth).astype("<f4").tofile(sd / "pts_birth.f32")
    if cols:
        np.concatenate(cols).tofile(sd / "pts_rgb.u8")
    n = len(tt)
    traj = np.c_[kd.apply(Rc, tc, p[:, :2]), np.full(n, zsens)].astype("<f4")
    head = heading_from_positions(traj).astype("<f4")
    for k in SOURCES:
        traj.tofile(sd / f"traj_{k}.f32")
        head.tofile(sd / f"head_{k}.f32")
    ref_xyz = np.c_[
        ref[:, :2], np.full(len(tt), zsens)
    ]  # the reference's own vertical position drifts (tens of m over a loop): drawn at the sensor height like the odometry and the LiDAR map
    ref_xyz.astype("<f4").tofile(sd / "traj_ref.f32")
    (tt - t0).astype("<f4").tofile(sd / "frame_t.f32")
    err = np.linalg.norm(traj[:, :2] - ref[:, :2], axis=1)
    np.stack([err] * 3).astype("<f4").tofile(sd / "err.f32")
    rmse = round(float(np.sqrt((err**2).mean())), 2)

    z = np.load(repo / f"data/super4dr_bag/{a.seq}/lidar_imu.npz")
    rng = np.random.default_rng(3)
    scans, scan_t, keep = [], [], {}
    has_lidar = "lid_pts" in z.files and not a.no_lidar  # some sequences carry the IMU only
    if has_lidar:  # read each array once: indexing the NpzFile re-reads the whole array every time
        lid_pts, lid_off, lid_stamp = z["lid_pts"], z["lid_off"], z["lid_stamp"]
    for f in range(len(r_t) if has_lidar else 0):
        X = lid_pts[lid_off[f] : lid_off[f + 1]].astype(np.float64)
        if len(X) < 50:
            continue
        W = X @ r_T[f, :3, :3].T + r_T[f, :3, 3]
        W[:, 2] += (
            zsens - r_T[f, 2, 3]
        )  # the reference's own vertical position drifts (tens of m over a loop): height from attitude only
        W = W.astype(np.float32)
        if f % a.scan_step == 0:
            scans.append(W[rng.choice(len(W), a.scan_points, replace=len(W) < a.scan_points)])
            scan_t.append(float(lid_stamp[f] - t0))
        if f % 2 == 0:
            key = voxel_keys(W, a.ref_voxel)
            _, u = np.unique(key, return_index=True)
            for kk, w in zip(key[u], W[u]):
                keep.setdefault(int(kk), (w, float(lid_stamp[f] - t0)))
    (np.stack(scans) if scans else np.zeros((0, 3))).astype("<f4").tofile(sd / "scans.f32")
    np.array(scan_t, "<f4").tofile(sd / "scans_t.f32")
    # the LiDAR map appears where and when the vehicle has seen it: points sorted by the time of their first observation
    ref_map = np.array([v[0] for v in keep.values()], np.float32).reshape(-1, 3)
    ref_birth = np.array([v[1] for v in keep.values()], np.float32)
    if len(ref_map) > a.ref_cap:
        sel = np.random.default_rng(0).choice(len(ref_map), a.ref_cap, replace=False)
        ref_map, ref_birth = ref_map[sel], ref_birth[sel]
    order = np.argsort(ref_birth, kind="stable")
    ref_map, ref_birth = ref_map[order], ref_birth[order]
    ref_map.astype("<f4").tofile(a.out / "ref_map.f32")
    ref_birth.astype("<f4").tofile(a.out / "ref_birth.f32")

    manifest = {
        "scene": a.seq,
        "single": True,
        **({"hide_radar_map": True} if a.hide_radar_map else {}),
        **(
            {}
            if has_lidar
            else {"no_fscore": True, "sensor_note": "radar only: no LiDAR scans in this recording"}
        ),
        **({} if (sd / "cam_index.json").exists() else {"no_camera": True}),
        "sessions": [
            {
                "name": a.seq,
                "dir": sd.name,
                "frames": n,
                "points": int(len(P)),
                **({"rgb_file": "pts_rgb.u8"} if cols else {}),
                "scans": len(scans),
                "scan_points": a.scan_points,
                "duration_s": float(tt[-1] - t0),
                "keyframe_t": [],
                "sensor_height_m": zsens,
            }
        ],
        "reference_map": {
            "file": "ref_map.f32",
            "z_flattened": True,  # map heights are relative to the sensor at the median pose height (colour_ref_map relies on it)
            "birth_file": "ref_birth.f32",
            "points": int(len(ref_map)),
            "voxel_m": a.ref_voxel,
            "ground_z": float(np.percentile(ref_map[:, 2], 3)) if len(ref_map) else zsens - 1.8,
            "bounds": (
                [ref_map.min(0).tolist(), ref_map.max(0).tolist()]
                if len(ref_map)
                else [(P.min(0) - [20, 20, 0]).tolist(), (P.max(0) + [20, 20, 0]).tolist()]
            ),
        },
        "edges": [],
        "rmse_recomputed_m": {a.seq: {"own": rmse}},
        "conventions": {
            "frame": "reference LiDAR world, metres, z up; odometry drawn after one rigid alignment onto the reference",
            "single_session": "no second session: nothing is placed or fused",
            "reference_use": "display and scoring only",
        },
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest))
    print(
        json.dumps(
            {
                "seq": a.seq,
                "frames": n,
                "points": int(len(P)),
                "ref_map": len(ref_map),
                "rmse_m": rmse,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
