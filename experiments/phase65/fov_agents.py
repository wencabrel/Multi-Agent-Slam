"""Phase 6.5 (GUIDELINE 6.5 primary design, public-data version): field-of-view pseudo-agents.  Two agents ride the SAME drive but each keeps only an azimuth sector of the radar (default: A sees azimuth <= +20 deg, B sees
azimuth >= -20 deg; the radar covers about +-60 deg, so the sectors overlap by 40 deg = 33 % of the field of view).

What makes them independent, and what does not (stated, not hidden):
  * each agent has only its own points: its own Doppler ego-velocity (from its sector alone), its own gyro-z bias (map sharpness of its own points), its own odometry; the IMU is the shared platform's IMU;
  * the points in the overlap sector are split between the agents at random, so no radar return is held by both (the earlier time-overlap split duplicated whole frames and was invalid, 2026-12-04);
  * agent B's odometry frame is moved by an arbitrary rigid motion (rotation + translation), so the relative pose of the two frames is NOT the identity; the fusion has to find it from the maps;
  * the agents are co-located and simultaneous (one vehicle): this is the guideline's stress test, not a multi-platform experiment.
The LiDAR reference is never read here.  Output: Phase 6 odometry caches `superdr_<seq>_<A|B>_ro.npz` for experiments/phase65/killer_demo.py --same-world.

usage: PYTHONPATH=. python experiments/phase65/fov_agents.py --repo . --src <phase6 cache dir> --out <dir> --seq canteen [--fov-a -90 20 --fov-b -20 90]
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


def sector_masks(az_deg: np.ndarray, fov_a, fov_b, rng) -> tuple[np.ndarray, np.ndarray]:
    """(in A, in B): a point in only one sector goes to that agent; a point in both goes to ONE of them, chosen at random"""
    ina = (az_deg >= fov_a[0]) & (az_deg <= fov_a[1])
    inb = (az_deg >= fov_b[0]) & (az_deg <= fov_b[1])
    both = ina & inb
    to_a = rng.random(len(az_deg)) < 0.5
    return ina & ~(both & ~to_a), inb & ~(both & to_a)


def time_masks(frame_of_point: np.ndarray, n_frames: int, span_a, span_b, rng):
    """pseudo-agents that drive DIFFERENT parts of the run: A keeps the frames in span_a, B the frames in span_b (fractions of the run); a point of a frame in both spans goes to ONE of them at random"""
    ina = (frame_of_point >= span_a[0] * n_frames) & (frame_of_point < span_a[1] * n_frames)
    inb = (frame_of_point >= span_b[0] * n_frames) & (frame_of_point < span_b[1] * n_frames)
    both = ina & inb
    to_a = rng.random(len(frame_of_point)) < 0.5
    return ina & ~(both & ~to_a), inb & ~(both & to_a)


def agent_velocity(radar, mask, velocity: str = "prior"):
    """the agent's own Doppler ego-velocity from its sector alone (frames with fewer than 8 points of the sector are holes); velocity = "prior": the ground-robot prior of radar_inertial_odometry.ego_velocities_prior"""
    xyz, vel, off = radar["xyz"], radar["velocity"], radar["offsets"]
    if velocity == "prior":
        pts, vs, offs = [], [], [0]
        for f in range(len(off) - 1):
            s = slice(off[f], off[f + 1])
            m = mask[s] if mask[s].sum() >= 8 else np.zeros(off[f + 1] - off[f], bool)
            pts.append(xyz[s][m]); vs.append(vel[s][m]); offs.append(offs[-1] + int(m.sum()))
        return rio.ego_velocities_prior({"xyz": np.concatenate(pts), "velocity": np.concatenate(vs), "offsets": np.array(offs)})
    v = np.full((len(off) - 1, 3), np.nan)
    for f in range(len(off) - 1):
        s = slice(off[f], off[f + 1])
        m = mask[s]
        if m.sum() >= 8:
            r = rio.p5odo.scan_lsq(xyz[s][m].astype(float), vel[s][m].astype(float))
            if r is not None and r[0] is not None:
                v[f] = r[0]
    for k in range(len(v)):
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else 0.0
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--src", type=Path, required=True, help="Phase 6 cache dir with superdr_<seq>_ro.npz (static points `pts`, `offsets`, `t`)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--fov-a", type=float, nargs=2, default=(-90.0, 20.0))
    ap.add_argument("--fov-b", type=float, nargs=2, default=(-20.0, 90.0))
    ap.add_argument("--span-a", type=float, nargs=2, default=None, help="time-chunk agents (Phase 7): A keeps the frames in this fraction of the run, B --span-b; replaces the azimuth sectors; points of frames in both are split at random")
    ap.add_argument("--span-b", type=float, nargs=2, default=None)
    ap.add_argument("--velocity", choices=("free", "prior"), default="prior", help="Doppler ego-velocity estimator of each agent (default: the ground-robot prior)")
    ap.add_argument("--mount-tilt", choices=("none", "pitch"), default="pitch", help="radar mounting pitch relative to the IMU, estimated by each agent (radar_inertial_odometry.estimate_mount_pitch)")
    ap.add_argument("--b-offset", type=float, nargs=3, default=(1.3, 40.0, -25.0), help="rotation (rad) and translation (m) that move agent B's odometry frame: its frame is NOT the identity")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    c = dict(np.load(a.src / f"superdr_{a.seq}_ro.npz"))
    radar = np.load(a.repo / f"data/super4dr_bag/{a.seq}/radar.npz")
    imu = np.load(a.repo / f"data/super4dr_bag/{a.seq}/lidar_imu.npz")
    t = radar["stamp"]
    if len(t) != len(c["t"]) or np.abs(t - c["t"]).max() > 1e-6:
        raise RuntimeError("cache and radar timestamps differ")
    rng = np.random.default_rng(0)
    raw_az = np.degrees(np.arctan2(radar["xyz"][:, 1], radar["xyz"][:, 0]))
    cache_az = np.degrees(np.arctan2(c["pts"][:, 1], c["pts"][:, 0]))
    if a.span_a is not None:
        nF = len(t)
        fr_raw = np.repeat(np.arange(nF), np.diff(radar["offsets"]))
        fr_cache = np.repeat(np.arange(nF), np.diff(c["offsets"]))
        raw_masks = dict(zip("AB", time_masks(fr_raw, nF, a.span_a, a.span_b, rng)))
        cache_masks = dict(zip("AB", time_masks(fr_cache, nF, a.span_a, a.span_b, rng)))
        frame_range = {"A": (int(a.span_a[0] * nF), int(a.span_a[1] * nF)), "B": (int(a.span_b[0] * nF), int(a.span_b[1] * nF))}
    else:
        raw_masks = dict(zip("AB", sector_masks(raw_az, a.fov_a, a.fov_b, rng)))
        cache_masks = dict(zip("AB", sector_masks(cache_az, a.fov_a, a.fov_b, rng)))
        frame_range = {"A": (0, len(t)), "B": (0, len(t))}
    ti = imu["imu_t"]
    R_ahrs = Slerp(ti, Rot.from_quat(imu["imu_q"]))(np.clip(t, ti[0], ti[-1])).as_matrix() @ rio.R_IC
    off = c["offsets"]
    info = {}
    for name in "AB":
        mk = cache_masks[name]
        pts = c["pts"][mk]
        cnt = np.add.reduceat(mk.astype(np.int64), off[:-1]) if len(mk) else np.zeros(len(t), np.int64)
        cnt[np.diff(off) == 0] = 0
        offs = np.concatenate([[0], np.cumsum(cnt)])
        f0, f1 = frame_range[name]                                 # the agent's own frames (the whole run for the azimuth-sector agents)
        static = [pts[offs[f] : offs[f + 1], :3].astype(float) for f in range(f0, f1)]
        ta, Ra = t[f0:f1], R_ahrs[f0:f1]
        v = agent_velocity(radar, raw_masks[name], a.velocity)[f0:f1]
        b, _ = rio.estimate_gyro_bias(imu, ta, v, static, Ra)
        tilt = rio._rz(-np.arctan2(Ra[:, 1, 0], Ra[:, 0, 0])) @ Ra
        R = rio._rz(rio.gyro_heading(imu, ta, Ra, np.radians(b))) @ tilt
        pitch = rio.estimate_mount_pitch(R, v) if a.mount_tilt == "pitch" else 0.0       # this agent's own estimate of the radar mounting pitch (radar + IMU only)
        R = rio.apply_mount_pitch(R, pitch)
        p = rio.integrate(R, v, ta)
        if name == "B":                                           # arbitrary rigid motion of B's frame
            phi, tx, ty = a.b_offset
            Rz = np.array([[np.cos(phi), -np.sin(phi), 0.0], [np.sin(phi), np.cos(phi), 0.0], [0.0, 0.0, 1.0]])
            R = np.einsum("ij,njk->nik", Rz, R)
            p = p @ Rz.T + np.array([tx, ty, 0.0])
        pts_a, offs_a = pts[offs[f0] : offs[f1]], offs[f0 : f1 + 1] - offs[f0]
        np.savez(a.out / f"superdr_{a.seq}_{name}_ro.npz", pts=pts_a, offsets=offs_a, R=R, p=p, t=ta, v=v)
        pts = pts_a
        t_keep = ta
        info[name] = {"points_kept": int(len(pts)), "share_of_static_points": round(len(pts) / len(c["pts"]), 3), "gyro_z_bias_deg_s": round(b, 4), "path_m": round(float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()), 1),
                      "speed_median_mps": round(float(np.median(np.linalg.norm(v, axis=1))), 2), "mount_pitch_deg": round(float(np.degrees(pitch)), 2)}
    print(json.dumps(info))


if __name__ == "__main__":
    main()
