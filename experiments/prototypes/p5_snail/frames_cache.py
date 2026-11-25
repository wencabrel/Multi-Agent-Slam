"""Stage 1a (pose side): per-session frame cache of static radar points + oracle poses.

Design: docs/design/p5_snail_prototype.md, "Caveat-closure protocol" (ADR 0010). Pose-reading
stage, like build_submaps.py. One cache per (dataset, session, sensor):
  pts [M, 5] float32: sensor-frame x, y, z, raw strength, strength normalised per range bin
  offsets [F+1], R [F,3,3], p [F,3] (session-local origin), t [F]
  gt_xy [F,2], gt_heading [F] in a frame shared by the sessions of that dataset (evaluation only)

usage:
  python -I .../frames_cache.py --repo . snail --role R --sensor oculii
  python -I .../frames_cache.py --repo . ntu --traj loop1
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

HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def static_and_normalise(frames: list[dict], k_sigma: float | None, range_bin: float):
    """Keep points with Doppler residual within k*sigma of the session median; add a 5th column:
    strength minus the session's median strength in its range bin. Returns (frames, stats).
    k_sigma=None skips the static filter (points already selected, e.g. by radar_odometry's
    Doppler inliers). Not inf: sigma can be 0 there and inf*0 = nan rejects everything."""
    if k_sigma is None:
        med, sigma = float("nan"), float("nan")
    else:
        res = np.concatenate([f["res"] for f in frames]).astype(np.float64)
        med = float(np.median(res))
        sigma = float(1.4826 * np.median(np.abs(res - med)))
        for f in frames:
            f["pts"] = f["pts"][np.abs(f["res"] - med) <= k_sigma * sigma]
    frames = [f for f in frames if len(f["pts"])]
    allp = np.concatenate([f["pts"] for f in frames])
    bins = (allp[:, 4] / range_bin).astype(int)
    nb = int(bins.max()) + 1
    table = np.array(
        [np.median(allp[bins == b, 3]) if np.any(bins == b) else np.nan for b in range(nb)]
    )
    for f in frames:
        b = np.minimum((f["pts"][:, 4] / range_bin).astype(int), nb - 1)
        f["pts"] = np.c_[f["pts"][:, :4], f["pts"][:, 3] - table[b]].astype(np.float32)
    return frames, dict(doppler_res_median=med, doppler_sigma=sigma, frames=len(frames))


def save_cache(path: Path, frames: list[dict], gt_xy, gt_heading, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        pts=np.concatenate([f["pts"] for f in frames]),
        offsets=np.concatenate([[0], np.cumsum([len(f["pts"]) for f in frames])]).astype(np.int64),
        R=np.array([f["R"] for f in frames]),
        p=np.array([f["p"] for f in frames]),
        t=np.array([f["t"] for f in frames]),
        gt_xy=np.asarray(gt_xy, float),
        gt_heading=np.asarray(gt_heading, float),
        meta=np.array(json.dumps(meta)),
    )


# ----------------------------------------------------------------------------- SNAIL
def cache_snail(repo: Path, role: str, sensor: str, out: Path) -> dict:
    from rosbags.typesys import Stores, get_typestore

    sys.path.insert(0, str(repo))
    from core.pipeline.datasets.reference import read_snail_full_traj

    cfg = yaml.safe_load((repo / "experiments/configs/p5_snail.yaml").read_text())
    ext = yaml.safe_load((repo / cfg["extrinsics_config"]).read_text())
    at = _load(repo / "scripts/aspect_dependence_test.py", "aspect_dependence_test")
    bs = _load(HERE / "build_submaps.py", "build_submaps")
    sub, sc, seq = cfg["submap"], ext["sensors"][sensor], cfg["sessions"][role]
    date = seq.split("/")[0][:8]
    rots = sc["x36d_R_sensor"]
    key = "default" if "default" in rots else date
    if key not in rots:
        raise ValueError(f"{sensor}: no extrinsic branch for {date}")
    tr = read_snail_full_traj(repo / cfg["data_root"] / "full_trajs" / seq / "utm50r_T_xt32.txt")
    body_R_xt32 = np.array(ext["body_R_xt32"], float)
    body_R_x36d = body_R_xt32 @ np.array(ext["x36d_R_xt32"], float).T
    origin = np.round(tr.xyz[0])
    st = at.SensorTrajectory(
        tr.t,
        tr.xyz,
        tr.quat_xyzw,
        origin,
        body_R_xt32,
        body_R_x36d @ np.array(rots[key], float),
        sc["body_p_sensor"],
        sub["max_interp_gap_s"],
    )
    t0 = time.time()
    frames = bs.extract_frames(
        repo / cfg["data_root"] / f"{seq}.bag",
        st,
        sc,
        cfg,
        sub,
        get_typestore(Stores.ROS1_NOETIC),
        at._fields_dtype,
    )
    frames, stats = static_and_normalise(frames, sub["k_sigma"], sub["power_range_bin_m"])
    gt_xy = np.array([f["p"][:2] + origin[:2] for f in frames])  # UTM: shared by all SNAIL runs
    gt_heading = np.array([np.arctan2(f["R"][1, 0], f["R"][0, 0]) for f in frames])
    meta = dict(
        dataset="snail",
        role=role,
        seq=seq,
        sensor=sensor,
        extrinsic=key,
        **stats,
        seconds=round(time.time() - t0),
    )
    save_cache(out / f"snail_{role}_{sensor}.npz", frames, gt_xy, gt_heading, meta)
    return meta


# ----------------------------------------------------------------------------- NTU4DRadLM
def cache_ntu(repo: Path, traj: str, out: Path) -> dict:
    """Local poses from gt_odom (locally consistent; loop1 drifts globally, ADR 0007).
    Evaluation positions/headings from GPS in a local ENU frame shared by loop1/2/3."""
    sys.path.insert(0, str(repo))
    from core.geom.trajectory_overlap import geodetic_to_enu
    from core.pipeline.datasets.ntu4dradlm import NTU4DRadLMLoader
    from core.pipeline.datasets.reference import read_gt_odom, read_ntu_gps

    cfg = yaml.safe_load((repo / "experiments/configs/p5_snail.yaml").read_text())
    ext = yaml.safe_load((repo / cfg["extrinsics_config"]).read_text())
    at = _load(repo / "scripts/aspect_dependence_test.py", "aspect_dependence_test")
    sub, sc = cfg["submap"], ext["sensors"]["oculii"]  # NTU radar is an Oculii Eagle (ADR 0006)
    root = repo / "data/ntu4dradlm"
    gt = read_gt_odom(root / traj / "gt_odom.txt")
    st = at.SensorTrajectory(
        gt.t,
        gt.xyz,
        gt.quat_xyzw,
        np.zeros(3),
        np.eye(3),
        np.eye(3),
        [0.0, 0.0, 0.0],
        sub["max_interp_gap_s"],
    )
    lo, hi = sub["height_range_m"]
    frames = []
    t0 = time.time()
    for fr in NTU4DRadLMLoader(root, traj):
        valid, R, p, v = st.at(fr.timestamp)
        if not valid[0] or np.linalg.norm(v[0]) < sub["v_min_mps"]:
            continue
        R, p, v = R[0], p[0], v[0]
        x = fr.points[:, :3].astype(np.float64)
        rng = np.linalg.norm(x, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            az = np.degrees(np.arctan2(x[:, 1], x[:, 0]))
            el = np.degrees(np.arcsin(np.clip(x[:, 2] / rng, -1, 1)))
        keep = (
            (rng > 0)
            & (rng <= sc["max_range_m"])
            & (np.abs(az) <= sc["az_half_fov_deg"])
            & (np.abs(el) <= sc["el_half_fov_deg"])
            & (x[:, 2] >= lo)
            & (x[:, 2] <= hi)
        )
        if not keep.any():
            continue
        x, rng = x[keep], rng[keep]
        vpred = (x / rng[:, None]) @ (R.T @ v)
        dop, pw = fr.points[keep, 3].astype(np.float64), fr.points[keep, 4].astype(np.float64)
        frames.append(
            dict(
                t=fr.timestamp,
                R=R,
                p=p,
                pts=np.c_[x, pw, rng].astype(np.float32),
                dop=dop,
                vpred=vpred,
            )
        )
    # Doppler sign is measured, not assumed (ADR 0006 §6)
    dop = np.concatenate([f["dop"] for f in frames])
    vp = np.concatenate([f["vpred"] for f in frames])
    m_minus, m_plus = np.median(np.abs(dop + vp)), np.median(np.abs(dop - vp))
    sign = -1.0 if m_minus <= m_plus else 1.0
    for f in frames:
        f["res"] = (f["dop"] - sign * f["vpred"]).astype(np.float32)
    frames, stats = static_and_normalise(frames, sub["k_sigma"], sub["power_range_bin_m"])
    # GPS -> ENU (origin: first valid fix of loop1, shared by all trajectories)
    g1 = read_ntu_gps(root / "loop1")
    ok1 = g1.status >= 0
    lat0, lon0, alt0 = g1.lat[ok1][0], g1.lon[ok1][0], g1.alt[ok1][0]
    g = read_ntu_gps(root / traj)
    ok = np.flatnonzero(g.status >= 0)
    ok = ok[np.argsort(g.t[ok], kind="stable")]  # np.interp needs increasing time
    ok = ok[np.concatenate([[True], np.diff(g.t[ok]) > 0])]
    enu = geodetic_to_enu(g.lat[ok], g.lon[ok], g.alt[ok], lat0, lon0, alt0)
    tf = np.array([f["t"] for f in frames])
    gx = np.interp(tf, g.t[ok], enu[:, 0])
    gy = np.interp(tf, g.t[ok], enu[:, 1])
    # heading from GPS motion over +-2 s
    gxa, gya = np.interp(tf + 2.0, g.t[ok], enu[:, 0]), np.interp(tf + 2.0, g.t[ok], enu[:, 1])
    gxb, gyb = np.interp(tf - 2.0, g.t[ok], enu[:, 0]), np.interp(tf - 2.0, g.t[ok], enu[:, 1])
    heading = np.arctan2(gya - gyb, gxa - gxb)
    gap = np.diff(g.t[ok]).max()
    meta = dict(
        dataset="ntu4dradlm",
        role=traj,
        seq=traj,
        sensor="oculii",
        doppler_sign=sign,
        doppler_med_abs_minus=float(m_minus),
        doppler_med_abs_plus=float(m_plus),
        gps_max_gap_s=float(gap),
        **stats,
        seconds=round(time.time() - t0),
    )
    save_cache(out / f"ntu_{traj}_oculii.npz", frames, np.c_[gx, gy], heading, meta)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/p5_snail/cache"))
    sp = ap.add_subparsers(dest="ds", required=True)
    a1 = sp.add_parser("snail")
    a1.add_argument("--role", required=True)
    a1.add_argument("--sensor", default="oculii", choices=("oculii", "ars548"))
    a2 = sp.add_parser("ntu")
    a2.add_argument("--traj", required=True, choices=("loop1", "loop2", "loop3"))
    a = ap.parse_args()
    repo = a.repo.resolve()
    out = (repo / a.out) if not a.out.is_absolute() else a.out
    meta = (
        cache_snail(repo, a.role, a.sensor, out)
        if a.ds == "snail"
        else cache_ntu(repo, a.traj, out)
    )
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
