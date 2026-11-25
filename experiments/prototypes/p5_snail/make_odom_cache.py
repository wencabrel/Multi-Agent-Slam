"""Frame cache from REAL radar-inertial odometry (Limit 1; replaces the oracle-pose cache).

Poses (R, p) and the static-point selection come from radar_odometry.py (Doppler LSQ inliers + gyro;
no ground truth). Strength normalisation per range bin uses the session's own data. The gt_xy /
gt_heading keys (evaluation only) come from the reference trajectory (SNAIL) or GPS (NTU), exactly
as in frames_cache.py. Output: outputs/p5_snail/cache/<name>_ro.npz, same format as frames_cache.

usage: python -I .../make_odom_cache.py --repo . --name snail_R_oculii
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gt_snail(repo: Path, role: str, t: np.ndarray):
    sys.path.insert(0, str(repo))
    from core.pipeline.datasets.reference import read_snail_full_traj

    cfg = yaml.safe_load((repo / "experiments/configs/p5_snail.yaml").read_text())
    ext = yaml.safe_load((repo / cfg["extrinsics_config"]).read_text())
    at = _load(repo / "scripts/aspect_dependence_test.py", "aspect_dependence_test")
    sc = ext["sensors"]["oculii"]
    tr = read_snail_full_traj(
        repo / cfg["data_root"] / "full_trajs" / cfg["sessions"][role] / "utm50r_T_xt32.txt"
    )
    bR_xt = np.array(ext["body_R_xt32"], float)
    bR_x36 = bR_xt @ np.array(ext["x36d_R_xt32"], float).T
    st = at.SensorTrajectory(
        tr.t,
        tr.xyz,
        tr.quat_xyzw,
        np.zeros(3),
        bR_xt,
        bR_x36 @ np.array(sc["x36d_R_sensor"]["default"], float),
        sc["body_p_sensor"],
        0.5,
    )
    valid, R, p, _ = st.at(t)
    return valid, p[:, :2], np.arctan2(R[:, 1, 0], R[:, 0, 0])


def gt_ntu(repo: Path, traj: str, t: np.ndarray):
    sys.path.insert(0, str(repo))
    from core.geom.trajectory_overlap import geodetic_to_enu
    from core.pipeline.datasets.reference import read_ntu_gps

    root = repo / "data/ntu4dradlm"
    g1 = read_ntu_gps(root / "loop1")
    o1 = g1.status >= 0
    lat0, lon0, alt0 = g1.lat[o1][0], g1.lon[o1][0], g1.alt[o1][0]
    g = read_ntu_gps(root / traj)
    ok = np.flatnonzero(g.status >= 0)
    ok = ok[np.argsort(g.t[ok], kind="stable")]
    ok = ok[np.r_[True, np.diff(g.t[ok]) > 0]]
    enu = geodetic_to_enu(g.lat[ok], g.lon[ok], g.alt[ok], lat0, lon0, alt0)
    gt_t = g.t[ok]
    valid = (t >= gt_t[0] + 2) & (t <= gt_t[-1] - 2)
    ip = lambda tt, c: np.interp(tt, gt_t, enu[:, c])  # noqa: E731
    xy = np.c_[ip(t, 0), ip(t, 1)]
    head = np.arctan2(ip(t + 2, 1) - ip(t - 2, 1), ip(t + 2, 0) - ip(t - 2, 0))
    return valid, xy, head


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--name", required=True, help="e.g. snail_R_oculii, ntu_loop1_oculii")
    a = ap.parse_args()
    repo = a.repo.resolve()
    fc = _load(HERE / "frames_cache.py", "frames_cache")
    cfg = yaml.safe_load((repo / "experiments/configs/p5_snail.yaml").read_text())
    o = np.load(repo / f"outputs/p5_snail/odometry/odom_{a.name}.npz")
    t, R, p, pts, off, v = o["t"], o["R"], o["p"], o["pts"], o["offsets"], o["v_radar"]
    moving = np.linalg.norm(np.nan_to_num(v), axis=1) >= cfg["submap"]["v_min_mps"]
    if a.name.startswith("snail"):
        valid, gxy, gh = gt_snail(repo, a.name.split("_")[1], t)
    else:
        valid, gxy, gh = gt_ntu(repo, a.name.split("_")[1], t)
    keep = np.flatnonzero(moving & valid & (np.diff(off) > 0))
    frames = [
        dict(
            t=t[k], R=R[k], p=p[k], pts=pts[off[k] : off[k + 1]], res=np.zeros(off[k + 1] - off[k])
        )
        for k in keep
    ]
    frames, stats = fc.static_and_normalise(
        frames, k_sigma=np.inf, range_bin=cfg["submap"]["power_range_bin_m"]
    )
    meta = dict(
        dataset=a.name.split("_")[0], role=a.name, odometry="radar_imu (no GT)", frames=len(frames)
    )
    fc.save_cache(
        repo / f"outputs/p5_snail/cache/{a.name}_ro.npz", frames, gxy[keep], gh[keep], meta
    )
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
