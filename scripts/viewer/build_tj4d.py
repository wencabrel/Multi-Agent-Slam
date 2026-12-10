"""Export one TJ4DRadSet sequence as a scene for the 3D viewer: 4D radar map, LiDAR sweep and map, camera image and the labelled 3-D boxes of every frame, in ONE fixed world.

TJ4DRadSet is an object-detection set: it carries NO poses (no ground-truth trajectory, no IMU).  To place the frames in one world the scene uses a LiDAR odometry computed here (the Phase 6.5 reference
scan-matching, experiments/phase65/reference_lidar_odometry.py); it is an estimate, not ground truth, and it is the only trajectory shown.  Radar points are the Doppler static inliers (as in the rest of the
pipeline), so moving objects do not enter the radar map; the LiDAR map is a voxelised accumulation of the sweeps and does keep trails of moving objects.  Frame ids are sequence * 10000 + index (10 Hz).
Labels are in the camera frame (KITTI convention: x right, y down, z forward; the box position is the bottom centre); the calibrations carry them into the radar frame and the odometry into the world.
The labels belong to the dataset: they are shown, nothing is predicted.

usage: PYTHONPATH=. python scripts/viewer/build_tj4d.py --repo . --seq 25 --out outputs/viewer/tj4d_seq25
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np

CLASSES = ["Car", "Pedestrian", "Cyclist", "Truck", "Other"]
FRAME_DT = 0.1


def _load(path: Path, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def read_tr(path: Path) -> np.ndarray:
    for line in path.read_text().splitlines():
        if line.startswith("Tr_velo_to_cam"):
            M = np.eye(4)
            M[:3, :4] = np.array(line.split(":")[1].split(), float).reshape(3, 4)
            return M
    raise ValueError(f"no Tr_velo_to_cam in {path}")


def read_p2(path: Path) -> np.ndarray:
    for line in path.read_text().splitlines():
        if line.startswith("P2"):
            return np.array(line.split(":")[1].split(), float).reshape(3, 4)
    raise ValueError(f"no P2 in {path}")


def colour_points(im: np.ndarray, p2: np.ndarray, tr: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """RGB of points given in the sensor frame whose Tr_velo_to_cam is `tr`: uint8 [n, 4], alpha 255 where the point is inside the image."""
    h, w = im.shape[:2]
    pc = pts.astype(np.float64) @ tr[:3, :3].T + tr[:3, 3]
    out = np.zeros((len(pts), 4), np.uint8)
    ok = pc[:, 2] > 0.5
    uvw = np.c_[pc[ok], np.ones(ok.sum())] @ p2.T
    u, v = np.round(uvw[:, 0] / uvw[:, 2]).astype(int), np.round(uvw[:, 1] / uvw[:, 2]).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx = np.flatnonzero(ok)[inside]
    out[idx, :3] = im[v[inside], u[inside]][:, ::-1]
    out[idx, 3] = 255
    return out


def read_labels(path: Path) -> list[tuple[int, np.ndarray, float, float, float, float]]:
    """(class, bottom centre in the camera frame, length, width, height, camera yaw)"""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) < 15:
            continue
        cls = CLASSES.index(f[0]) if f[0] in CLASSES else CLASSES.index("Other")
        h, w, ln = (float(x) for x in f[8:11])
        out.append((cls, np.array([*(float(x) for x in f[11:14]), 1.0]), ln, w, h, float(f[14])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lidar-points", type=int, default=7000)
    ap.add_argument("--per-frame", type=int, default=400, help="radar static points kept per frame")
    ap.add_argument("--ref-voxel", type=float, default=0.25)
    ap.add_argument("--width", type=int, default=384)
    a = ap.parse_args()
    import cv2

    repo = a.repo.resolve()
    lo = _load(repo / "experiments/phase65/reference_lidar_odometry.py", "rlo")
    rio = _load(repo / "experiments/phase65/radar_inertial_odometry.py", "rio")
    bs = _load(Path(__file__).resolve().parent / "build_scene.py", "build_scene")
    d = repo / "data"
    rad = d / "tj4dradset/training"
    lid_cal = d / "tj4dradset_lidar/TJ4DRadSet_LiDAR/training/calib"
    img_dir = d / "tj4dradset_nonpublic/training/image_2"
    ids = sorted(
        int(p.stem) for p in (rad / "velodyne").glob("*.bin") if int(p.stem) // 10000 == a.seq
    )
    if not ids:
        raise SystemExit(f"no frames for sequence {a.seq}")
    n = len(ids)
    sd = a.out / "session_day"
    sd.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(d / "TJ4DRadSet_LiDAR/TJ4DRadSet_LiDAR.zip")
    rng = np.random.default_rng(0)

    # ---- LiDAR odometry of the whole sequence (the only poses) ----
    lid = [
        np.frombuffer(
            zf.read(f"TJ4DRadSet_LiDAR/training/velodyne/{i:06d}.bin"), np.float32
        ).reshape(-1, 4)[:, :3]
        for i in ids
    ]
    off = np.r_[0, np.cumsum([len(x) for x in lid])]
    T_wl = lo.run(np.concatenate(lid), off, verbose=False)  # world <- LiDAR frame, one per frame

    # ---- calibration: the radar and LiDAR frames of the sequence (checked constant over the sequence) ----
    trs_r = [read_tr(rad / "calib" / f"{i:06d}.txt") for i in ids]
    trs_l = [read_tr(lid_cal / f"{i:06d}.txt") for i in ids]
    calib_spread = max(float(np.abs(x - trs_r[0]).max()) for x in trs_r), max(
        float(np.abs(x - trs_l[0]).max()) for x in trs_l
    )
    tr_r, tr_l = trs_r[0], trs_l[0]
    T_lr = np.linalg.inv(tr_l) @ tr_r  # LiDAR <- radar
    T_wr = T_wl @ T_lr  # world <- radar frame, per frame (the vehicle pose that is drawn)
    cam_to_rad = np.linalg.inv(tr_r)

    # ---- radar static points (Doppler inliers) placed in the world; ego speed checked against the LiDAR odometry ----
    xyz, vel, roff = [], [], [0]
    for i in ids:
        R8 = np.fromfile(rad / "velodyne" / f"{i:06d}.bin", np.float32).reshape(-1, 8)
        xyz.append(R8[:, :3])
        vel.append(R8[:, 3])
        roff.append(roff[-1] + len(R8))
    static: list = []
    v_ego = rio.ego_velocities(
        {"xyz": np.concatenate(xyz), "velocity": np.concatenate(vel), "offsets": np.array(roff)},
        static,
    )
    t = np.arange(n) * FRAME_DT
    sp_lidar = np.linalg.norm(np.gradient(T_wr[:, :3, 3], t, axis=0), axis=1)
    sp_radar = np.linalg.norm(v_ego, axis=1)
    speed_check = {
        "median_lidar_odometry_m_s": round(float(np.median(sp_lidar)), 2),
        "median_radar_doppler_m_s": round(float(np.median(sp_radar)), 2),
        "correlation": round(float(np.corrcoef(sp_lidar, sp_radar)[0, 1]), 3),
    }

    p2 = read_p2(rad / "calib" / f"{ids[0]:06d}.txt")
    pts, birth, scans, scans_cls, pts_rgb, scans_rgb, boxes, jpgs, offs, lens = (
        [] for _ in range(10)
    )
    keep, pos = {}, 0
    for k, fid in enumerate(ids):
        S = static[k]
        im_full = cv2.imread(str(img_dir / f"{fid:06d}.png"))
        if len(S) > a.per_frame:
            S = S[rng.choice(len(S), a.per_frame, replace=False)]
        if len(S):
            pts_rgb.append(
                colour_points(im_full, p2, tr_r, S)
                if im_full is not None
                else np.zeros((len(S), 4), np.uint8)
            )
            pts.append((S @ T_wr[k, :3, :3].T + T_wr[k, :3, 3]).astype(np.float32))
            birth.append(np.full(len(S), t[k], np.float32))
        L = lid[k].astype(np.float64)
        W = (L @ T_wl[k, :3, :3].T + T_wl[k, :3, 3]).astype(np.float32)
        # the sweep: every LiDAR point inside a labelled box (class kept, at most a third of the sweep) + random others
        lab = read_labels(rad / "label_2" / f"{fid:06d}.txt")
        cls_pt = np.zeros(len(L), np.uint8)
        for cls, c_cam, ln, w, h, ry in lab:
            c = (np.linalg.inv(tr_l) @ c_cam)[:3]
            dv = np.linalg.inv(tr_l)[:3, :3] @ np.array([np.cos(ry), 0.0, -np.sin(ry)])
            yaw = np.arctan2(dv[1], dv[0])
            q = L - c
            x = np.cos(-yaw) * q[:, 0] - np.sin(-yaw) * q[:, 1]
            y = np.sin(-yaw) * q[:, 0] + np.cos(-yaw) * q[:, 1]
            inb = (
                (np.abs(x) <= ln / 2 + 0.2)
                & (np.abs(y) <= w / 2 + 0.2)
                & (q[:, 2] >= -0.2)
                & (q[:, 2] <= h + 0.2)
            )
            cls_pt[inb & (cls_pt == 0)] = cls + 1
        obj = np.flatnonzero(cls_pt)
        if len(obj) > a.lidar_points // 3:
            obj = rng.choice(obj, a.lidar_points // 3, replace=False)
        rest = rng.choice(np.flatnonzero(cls_pt == 0), a.lidar_points - len(obj), replace=False)
        sel = np.r_[obj, rest]
        scans.append(W[sel])
        scans_cls.append(cls_pt[sel])
        L_rgb = (
            colour_points(im_full, p2, tr_l, L)
            if im_full is not None
            else np.zeros((len(L), 4), np.uint8)
        )
        scans_rgb.append(L_rgb[sel])
        if k % 2 == 0:
            key = bs.voxel_keys(W, a.ref_voxel)
            _, u = np.unique(key, return_index=True)
            for kk, w, ui in zip(key[u], W[u], u):
                e = keep.get(int(kk))
                if e is None:
                    keep[int(kk)] = (w, float(t[k]), L_rgb[ui])
                elif (
                    e[2][3] == 0 and L_rgb[ui][3] > 0
                ):  # first frame whose camera really sees this voxel
                    keep[int(kk)] = (e[0], e[1], L_rgb[ui])
        for cls, c_cam, ln, w, h, ry in read_labels(rad / "label_2" / f"{fid:06d}.txt"):
            c = T_wr[k] @ cam_to_rad @ c_cam  # bottom centre in the world
            dvec = T_wr[k, :3, :3] @ cam_to_rad[:3, :3] @ np.array([np.cos(ry), 0.0, -np.sin(ry)])
            boxes.append([k, cls, c[0], c[1], c[2], ln, w, h, float(np.arctan2(dvec[1], dvec[0]))])
        im = cv2.imread(str(img_dir / f"{fid:06d}.png"))
        if im is not None:
            im = cv2.resize(
                im,
                (a.width, int(im.shape[0] * a.width / im.shape[1])),
                interpolation=cv2.INTER_AREA,
            )
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 72])
            jpgs.append(buf.tobytes())
            offs.append(pos)
            lens.append(len(buf))
            pos += len(buf)

    P = np.concatenate(pts).astype("<f4")
    for k in bs.SOURCES:
        P.tofile(sd / f"pts_{k}.f32")
    np.concatenate(birth).astype("<f4").tofile(sd / "pts_birth.f32")
    traj = T_wr[:, :3, 3].astype("<f4")
    head = bs.heading_from_positions(traj).astype("<f4")
    for k in bs.SOURCES:
        traj.tofile(sd / f"traj_{k}.f32")
        head.tofile(sd / f"head_{k}.f32")
    traj.tofile(sd / "traj_ref.f32")
    ft = t.astype("<f4")
    ft.tofile(sd / "frame_t.f32")
    np.zeros((3, n), "<f4").tofile(sd / "err.f32")
    np.stack(scans).astype("<f4").tofile(sd / "scans.f32")
    np.stack(scans_cls).astype(np.uint8).tofile(sd / "scans_cls.u8")
    ft.tofile(sd / "scans_t.f32")
    np.array(boxes, "<f4").reshape(-1, 9).tofile(sd / "boxes.f32")
    # the LiDAR map appears where and when the vehicle has seen it: points sorted by the time of their first observation
    ref_map = np.array([v[0] for v in keep.values()], np.float32)
    ref_birth = np.array([v[1] for v in keep.values()], np.float32)
    ref_rgb = np.array([v[2] for v in keep.values()], np.uint8)  # colour at the first observation
    if len(ref_map) > 400000:
        sel = np.random.default_rng(0).choice(len(ref_map), 400000, replace=False)
        ref_map, ref_birth = ref_map[sel], ref_birth[sel]
        ref_rgb = ref_rgb[sel]
    order = np.argsort(ref_birth, kind="stable")
    ref_map, ref_birth = ref_map[order], ref_birth[order]
    ref_rgb[order].tofile(a.out / "ref_rgb.u8")
    np.concatenate(pts_rgb).tofile(sd / "pts_rgb.u8")
    np.stack(scans_rgb).tofile(sd / "scans_rgb.u8")
    ref_map.astype("<f4").tofile(a.out / "ref_map.f32")
    ref_birth.astype("<f4").tofile(a.out / "ref_birth.f32")
    if jpgs:
        (sd / "cam_color.bin").write_bytes(b"".join(jpgs))
        (sd / "cam_index.json").write_text(
            json.dumps(
                {
                    "fps": 1 / FRAME_DT,
                    "width": a.width,
                    "streams": {"color": {"t": ft.tolist(), "off": offs, "len": lens}},
                }
            )
        )
    cnt = {c: int(sum(1 for b in boxes if CLASSES[int(b[1])] == c)) for c in CLASSES}
    manifest = {
        "scene": f"TJ4DRadSet sequence {a.seq:02d}",
        "single": True,
        "boxes": True,
        "classes": CLASSES,
        "sessions": [
            {
                "name": f"tj4d_seq{a.seq:02d}",
                "dir": sd.name,
                "frames": n,
                "points": int(len(P)),
                "rgb_file": "pts_rgb.u8",
                "scans_rgb_file": "scans_rgb.u8",
                "scans": n,
                "scan_points": a.lidar_points,
                "duration_s": float(ft[-1]),
                "keyframe_t": [],
                "sensor_height_m": float(np.median(traj[:, 2])),
            }
        ],
        "reference_map": {
            "file": "ref_map.f32",
            "birth_file": "ref_birth.f32",
            "rgb_file": "ref_rgb.u8",
            "points": int(len(ref_map)),
            "voxel_m": a.ref_voxel,
            "ground_z": float(np.percentile(ref_map[:, 2], 3)),
            "bounds": [ref_map.min(0).tolist(), ref_map.max(0).tolist()],
        },
        "edges": [],
        "box_counts": cnt,
        "rmse_recomputed_m": {},
        "conventions": {
            "frame": "world of the LiDAR odometry (first frame = origin), z up",
            "trajectory": "LiDAR odometry computed here: an estimate, TJ4DRadSet has no ground-truth poses",
            "labels": "dataset 3-D boxes of the current frame, shown as given",
            "radar_points": f"Doppler static inliers, at most {a.per_frame} per frame",
            "lidar_map": "voxelised accumulation of the sweeps; moving objects leave trails",
            "lidar_sweep": "LiDAR points inside a labelled box are coloured by the box class (checked against the 3-D boxes of the dataset)",
            "calibration_spread": calib_spread,
            "ego_speed_check": speed_check,
        },
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest))
    print(
        json.dumps(
            {
                "seq": a.seq,
                "frames": n,
                "radar_pts": int(len(P)),
                "path_m": round(float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum()), 1),
                "boxes": cnt,
                "speed_check": speed_check,
                "calib_spread": calib_spread,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
