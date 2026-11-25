"""Stage 1 of the SNAIL Phase 5 prototype: oracle-odometry submaps.

Design: docs/design/p5_snail_prototype.md (ADR 0010). The ONLY stage that reads reference
poses, used only as odometry would be: stacking scans into each keyframe's LOCAL frame.
Writes two files per session:
  submaps.npz       local-frame voxels (xyz mean, z max, Power) per keyframe — no poses
  keyframes_gt.npz  global keyframe xy/yaw — read by evaluate.py only

usage: python -I experiments/prototypes/p5_snail/build_submaps.py --repo . [--roles R S D]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml


def _load_aspect(repo: Path):
    spec = importlib.util.spec_from_file_location(
        "aspect_dependence_test", repo / "scripts" / "aspect_dependence_test.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def voxel_reduce(xyz: np.ndarray, power: np.ndarray, vox: float):
    """-> (mean xyz [V,3], max z [V], mean power [V]) over occupied voxels."""
    k = np.floor(xyz / vox).astype(np.int64)
    _, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    mean = np.stack([np.bincount(inv, weights=xyz[:, i]) / cnt for i in range(3)], 1)
    zmax = np.full(len(cnt), -np.inf)
    np.maximum.at(zmax, inv, xyz[:, 2])
    pmean = np.bincount(inv, weights=power) / cnt
    return mean.astype(np.float32), zmax.astype(np.float32), pmean.astype(np.float32)


def keyframe_indices(path: np.ndarray, spacing: float) -> np.ndarray:
    """First frame index at each multiple of `spacing` metres of path."""
    marks = np.arange(0.0, path[-1] + 1e-9, spacing)
    return np.unique(np.searchsorted(path, marks))


def extract_frames(bag: Path, st, sc, ch, sub, ts, dtype_fn, max_frames=None):
    """Per moving frame: sensor-frame in-FOV points (x,y,z,power,range), Doppler residual,
    sensor pose (R, p) and velocity. Static selection happens later (needs session sigma)."""
    from rosbags.rosbag1 import Reader

    lo, hi = sub["height_range_m"]
    frames = []
    dtype = None
    with Reader(bag) as r:
        conns = [c for c in r.connections if c.topic == sc["topic"]]
        if not conns:
            raise FileNotFoundError(f"{bag}: no {sc['topic']}")
        for c, _, raw in r.messages(connections=conns):
            if max_frames is not None and len(frames) >= max_frames:
                break
            m = ts.deserialize_ros1(raw, c.msgtype)
            n = m.width * m.height
            if n == 0:
                continue
            if dtype is None:
                dtype = dtype_fn(m, ("x", "y", "z", sc["strength"], sc["doppler"]))
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            valid, R, p, v = st.at(t)
            if not valid[0] or np.linalg.norm(v[0]) < sub["v_min_mps"]:
                continue
            R, p, v = R[0], p[0], v[0]
            a = np.frombuffer(m.data, dtype=dtype, count=n)
            xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
            rng = np.linalg.norm(xyz, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
                el = np.degrees(np.arcsin(np.clip(xyz[:, 2] / rng, -1, 1)))
            pw = a[sc["strength"]].astype(np.float64)
            dop = a[sc["doppler"]].astype(np.float64)
            keep = (
                np.isfinite(xyz).all(1)
                & np.isfinite(pw)
                & np.isfinite(dop)
                & (rng > 0)
                & (rng <= sc["max_range_m"])
                & (np.abs(az) <= sc["az_half_fov_deg"])
                & (np.abs(el) <= sc["el_half_fov_deg"])
                & (xyz[:, 2] >= lo)
                & (xyz[:, 2] <= hi)
            )
            if not keep.any():
                continue
            xyz, rng, pw, dop = xyz[keep], rng[keep], pw[keep], dop[keep]
            vpred = (xyz / rng[:, None]) @ (R.T @ v)
            frames.append(
                dict(
                    t=t,
                    R=R,
                    p=p,
                    pts=np.c_[xyz, pw, rng].astype(np.float32),
                    res=(dop + vpred).astype(np.float32),  # sign -1 measured (aspect test)
                )
            )
    return frames


def build_session(
    repo: Path, cfg: dict, ext: dict, role: str, at, out: Path, max_frames=None
) -> dict:
    from rosbags.typesys import Stores, get_typestore

    sys.path.insert(0, str(repo))
    from core.pipeline.datasets.reference import read_snail_full_traj

    sub = cfg["submap"]
    sc = ext["sensors"][cfg["sensor"]]
    seq = cfg["sessions"][role]
    root = repo / cfg["data_root"]
    tr = read_snail_full_traj(root / "full_trajs" / seq / "utm50r_T_xt32.txt")
    body_R_xt32 = np.array(ext["body_R_xt32"], float)
    body_R_x36d = body_R_xt32 @ np.array(ext["x36d_R_xt32"], float).T
    body_R_s = body_R_x36d @ np.array(sc["x36d_R_sensor"]["default"], float)
    origin = np.round(tr.xyz[0])  # per-session origin; only differences used in stage 1
    st = at.SensorTrajectory(
        tr.t,
        tr.xyz,
        tr.quat_xyzw,
        origin,
        body_R_xt32,
        body_R_s,
        sc["body_p_sensor"],
        sub["max_interp_gap_s"],
    )
    t0 = time.time()
    frames = extract_frames(
        root / f"{seq}.bag",
        st,
        sc,
        cfg,
        sub,
        get_typestore(Stores.ROS1_NOETIC),
        at._fields_dtype,
        max_frames,
    )
    # static selection: Doppler residual within k*sigma of the session median (aspect-test rule)
    res_all = np.concatenate([f["res"] for f in frames]).astype(np.float64)
    med = float(np.median(res_all))
    sigma = float(1.4826 * np.median(np.abs(res_all - med)))
    for f in frames:
        f["pts"] = f["pts"][np.abs(f["res"] - med) <= sub["k_sigma"] * sigma]
    frames = [f for f in frames if len(f["pts"])]
    # Power normalisation: session's own median per range bin
    allp = np.concatenate([f["pts"] for f in frames])
    rb = sub["power_range_bin_m"]
    bins = (allp[:, 4] / rb).astype(int)
    nb = int(bins.max()) + 1
    table = np.array(
        [np.median(allp[bins == b, 3]) if np.any(bins == b) else np.nan for b in range(nb)]
    )
    del allp
    # path length along the sensor track (frame order = time order)
    P = np.array([f["p"] for f in frames])
    path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    kf = keyframe_indices(path, sub["keyframe_spacing_m"])
    vox_xyz, vox_z, vox_pw, offsets = [], [], [], [0]
    gt_xy, gt_yaw = [], []
    for k in kf:
        sel = np.flatnonzero(np.abs(path - path[k]) <= sub["half_window_path_m"])
        Rk, pk = frames[k]["R"], frames[k]["p"]
        chunks, pws = [], []
        for j in sel:
            f = frames[j]
            local = ((f["pts"][:, :3].astype(np.float64) @ f["R"].T + f["p"]) - pk) @ Rk
            b = np.minimum((f["pts"][:, 4] / rb).astype(int), nb - 1)
            chunks.append(local)
            pws.append(f["pts"][:, 3] - table[b])
        local = np.concatenate(chunks)
        pw = np.concatenate(pws)
        keep = (np.hypot(local[:, 0], local[:, 1]) <= sub["crop_radius_m"]) & np.isfinite(pw)
        m, z, pm = voxel_reduce(local[keep], pw[keep], sub["voxel_m"])
        vox_xyz.append(m)
        vox_z.append(z)
        vox_pw.append(pm)
        offsets.append(offsets[-1] + len(m))
        fwd = Rk[:, 0]
        gt_xy.append(pk[:2] + origin[:2])
        gt_yaw.append(np.arctan2(fwd[1], fwd[0]))
    d = out / role
    d.mkdir(parents=True, exist_ok=True)
    np.savez(
        d / "submaps.npz",
        xyz=np.concatenate(vox_xyz),
        zmax=np.concatenate(vox_z),
        power=np.concatenate(vox_pw),
        offsets=np.array(offsets, np.int64),
    )
    np.savez(d / "keyframes_gt.npz", xy=np.array(gt_xy), yaw=np.array(gt_yaw), path=path[kf])
    rep = dict(
        role=role,
        seq=seq,
        frames=len(frames),
        keyframes=len(kf),
        path_m=float(path[-1]),
        doppler_res_median=med,
        doppler_sigma=sigma,
        voxels_per_submap_median=float(np.median(np.diff(offsets))),
        seconds=round(time.time() - t0),
    )
    (d / "build_report.json").write_text(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("experiments/configs/p5_snail.yaml"))
    ap.add_argument("--roles", nargs="*", default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="smoke test only")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    repo = a.repo.resolve()
    cfg = yaml.safe_load((repo / a.config).read_text())
    ext = yaml.safe_load((repo / cfg["extrinsics_config"]).read_text())
    at = _load_aspect(repo)
    out = a.out_dir.resolve() if a.out_dir else repo / cfg["out_dir"]
    for role in a.roles or list(cfg["sessions"]):
        print(json.dumps(build_session(repo, cfg, ext, role, at, out, a.max_frames)), flush=True)


if __name__ == "__main__":
    main()
