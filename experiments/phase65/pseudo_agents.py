"""Phase 6.5 (GUIDELINE 6.5 / 7, pseudo-multi-agent stress test): cut ONE Super4DR recording into partially overlapping pseudo-agents, each with its own radar-inertial odometry.

Honest framing: the agents are not simultaneous platforms; they are time segments of one recording, treated as independent sessions.  What makes them independent:
  * each agent keeps only its own frames (radar + IMU),
  * its odometry frame starts at the identity (heading 0, position 0): the relative pose between agents is NOT given, the fusion has to find it from the radar maps,
  * its gyro-z bias is estimated from its own segment's map (radar_inertial_odometry.estimate_gyro_bias), the tilt is the AHRS tilt (gravity, a shared physical reference).
The LiDAR reference is never read here.  Output: Phase 6 odometry caches `superdr_<seq>_<A|B|C>_ro.npz` (same layout as make_ahrs_cache.py) for experiments/phase6 / killer_demo.py --same-world.

usage: PYTHONPATH=. python experiments/phase65/pseudo_agents.py --repo . --src <phase6 cache dir> --out <dir> --seq canteen --split 0:0.65 0.35:1.0
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("rio", HERE / "radar_inertial_odometry.py")
rio = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rio)


def agent_poses(imu, t, v, static, R_ahrs):
    """own-frame radar-inertial odometry of one agent: heading = integrated gyro minus the bias estimated from this agent's map, AHRS tilt, heading 0 and position 0 at its first frame"""
    b, _ = rio.estimate_gyro_bias(imu, t, v, static, R_ahrs)
    tilt = rio._rz(-np.arctan2(R_ahrs[:, 1, 0], R_ahrs[:, 0, 0])) @ R_ahrs
    R = rio._rz(rio.gyro_heading(imu, t, R_ahrs, np.radians(b))) @ tilt
    return R, rio.integrate(R, v, t), b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--src", type=Path, required=True, help="Phase 6 cache dir holding superdr_<seq>_ro.npz (static points `pts`, `offsets`, `t`)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--split", nargs="+", required=True, help="time fractions of the recording, one 'a:b' per agent, e.g. 0:0.65 0.35:1.0")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    c = dict(np.load(a.src / f"superdr_{a.seq}_ro.npz"))
    radar = np.load(a.repo / f"data/super4dr_bag/{a.seq}/radar.npz")
    imu = np.load(a.repo / f"data/super4dr_bag/{a.seq}/lidar_imu.npz")
    t = radar["stamp"]
    if len(t) != len(c["t"]) or np.abs(t - c["t"]).max() > 1e-6:
        raise RuntimeError("cache and radar timestamps differ")
    static = []
    v = rio.ego_velocities(radar, static)
    ti = imu["imu_t"]
    R_ahrs = Slerp(ti, Rot.from_quat(imu["imu_q"]))(np.clip(t, ti[0], ti[-1])).as_matrix() @ rio.R_IC
    n, off = len(t), c["offsets"]
    info = {}
    for name, sp in zip("ABCDEF", a.split):
        f0, f1 = (float(x) for x in sp.split(":"))
        i0, i1 = int(round(f0 * n)), int(round(f1 * n))
        sl = slice(i0, i1)
        R, p, b = agent_poses(imu, t[sl], v[sl], static[sl], R_ahrs[sl])
        o = off[i0 : i1 + 1] - off[i0]
        out = dict(pts=c["pts"][off[i0] : off[i1]], offsets=o, R=R, p=p, t=t[sl], v=v[sl])
        np.savez(a.out / f"superdr_{a.seq}_{name}_ro.npz", **out)
        info[name] = {"frames": [i0, i1], "seconds": round(float(t[i1 - 1] - t[i0]), 1), "gyro_z_bias_deg_s": round(b, 4), "path_m": round(float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()), 1)}
    print(json.dumps(info))


if __name__ == "__main__":
    main()
