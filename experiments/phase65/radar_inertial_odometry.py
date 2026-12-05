"""Phase 6.5: radar-inertial odometry of the Super4DR sequences (the method: radar + IMU only, no LiDAR).

  * ego-velocity of every radar frame from the Doppler (robust LSQ, `scan_lsq` of the Phase 5 prototype), canonical frame (x forward, y left, z up);
  * attitude: the IMU's own gravity-aligned orientation R_wi(t) (AHRS) composed with the IMU -> radar rotation R_ic = Rz(-90 deg) (fitted on four sequences, experiments/phase65/calibrate_imu.py: yaw -87.5 ..
    -94.3 deg, tilt < 1.5 deg except one fit);  --attitude gyro integrates the raw gyro instead (Phase 2 vehicle logic);
  * position: trapezoidal integration of the world-frame velocity.
  * --attitude gyrobias (the heading fix): measured on the four sequences (2026-12-04), the AHRS heading wanders by 5.4 deg rms (-16 .. +11 deg) from the true heading while the raw gyro z has a nearly constant
    bias of 0.09-0.12 deg/s (heading error 0.6-1.3 deg rms once it is removed); the platform never stops, so the bias cannot be read at rest.  It is estimated from the radar's own map: the heading is the integrated
    gyro (vertical component through the AHRS tilt) minus a bias b, and b minimises the number of occupied 0.5 m ground cells of the accumulated static radar points (a wrong heading smears every wall seen for
    many seconds).  Tilt stays the AHRS tilt.  No LiDAR is read.

usage: PYTHONPATH=. python experiments/phase65/radar_inertial_odometry.py --repo . --seq canteen canteen_night library library_night [--attitude ahrs|gyro]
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
_p = importlib.util.spec_from_file_location("p5odo", HERE.parent / "prototypes/p5_snail/radar_odometry.py")
p5odo = importlib.util.module_from_spec(_p)
_p.loader.exec_module(p5odo)
_e = importlib.util.spec_from_file_location("traj_eval", HERE.parent / "front_end/traj_eval.py")
traj_eval = importlib.util.module_from_spec(_e)
_e.loader.exec_module(traj_eval)

R_IC = Rot.from_euler("z", -90.0, degrees=True).as_matrix()          # IMU -> radar (canonical), see calibrate_imu.py


BAND = (-0.4, 3.0)        # sensor-relative height band of the static points used by the heading cost (same band as the Phase 6.5 scoring)


def ego_velocities(radar, static_out: list | None = None) -> np.ndarray:
    """per-frame ego velocity; if `static_out` is a list, the Doppler-inlier (static) points of every frame are appended to it (empty array where the fit failed)"""
    xyz, vel, off = radar["xyz"], radar["velocity"], radar["offsets"]
    v = np.full((len(off) - 1, 3), np.nan)
    for f in range(len(off) - 1):
        s = slice(off[f], off[f + 1])
        r = p5odo.scan_lsq(xyz[s].astype(float), vel[s].astype(float))
        if r is not None and r[0] is not None:
            v[f] = r[0]
        if static_out is not None:
            static_out.append(xyz[s][r[1]].astype(float) if r is not None and r[0] is not None else np.zeros((0, 3)))
    for k in range(len(v)):                                            # holes: previous velocity
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else 0.0
    return v


def ego_velocities_prior(radar, static_out: list | None = None, sigma_lat: float = 0.1, sigma_vert: float = 0.1, sigma_floor: float = 0.05) -> np.ndarray:
    """per-frame ego velocity with a GROUND-ROBOT PRIOR: the MAP estimate from the Doppler inliers (the same inliers as ego_velocities) with a zero-mean Gaussian prior on the lateral and vertical components,
        min_v  sum_i (u_i . v + vr_i)^2 / s_r^2 + v_y^2 / sigma_lat^2 + v_z^2 / sigma_vert^2,        s_r = the frame's own residual scale (MAD of the inliers, floor sigma_floor).
    Measured 2026-12-04 (four Super4DR sequences, scored against the LiDAR reference): the free fit has a vertical velocity of 1.1 / 1.0 m/s rms on the two day runs (true: 0.1; the radar sees little elevation
    spread) and a lateral rms of 0.25 m/s on library (true 0.13); well-conditioned frames are dominated by the data, ill-conditioned frames fall back to the prior.  Horizontal ATE canteen 1.45 -> 0.87 m,
    library 4.93 -> 3.59 m, nights unchanged; flat for sigma 0.05-0.2 m/s (0.1 = the measured lateral / vertical speeds of the platform: 0.07-0.18 m/s rms).  Forcing the components to exactly zero is worse
    on the night runs (0.43 -> 1.12 m): the lateral velocity has a real part."""
    xyz, vel, off = radar["xyz"], radar["velocity"], radar["offsets"]
    v = np.full((len(off) - 1, 3), np.nan)
    for f in range(len(off) - 1):
        s = slice(off[f], off[f + 1])
        P, V = xyz[s].astype(float), vel[s].astype(float)
        r = p5odo.scan_lsq(P, V)
        if r is not None and r[0] is not None:
            v0, keep = r
            u = P[keep] / np.linalg.norm(P[keep], axis=1, keepdims=True)
            b = -V[keep]
            sr = max(1.4826 * np.median(np.abs(u @ v0 - b)), sigma_floor)
            A = u.T @ u / sr**2 + np.diag([0.0, 1.0 / sigma_lat**2, 1.0 / sigma_vert**2])
            v[f] = np.linalg.solve(A, u.T @ b / sr**2)
        if static_out is not None:
            static_out.append(P[r[1]] if r is not None and r[0] is not None else np.zeros((0, 3)))
    for k in range(len(v)):                                            # holes: previous velocity
        if not np.isfinite(v[k]).all():
            v[k] = v[k - 1] if k else 0.0
    return v


def estimate_mount_pitch(R, v, min_speed: float = 0.5) -> float:
    """pitch (rad) of the radar's forward axis relative to the gravity-aligned IMU frame, from radar + IMU only: a ground robot on level ground has ~zero MEAN world vertical velocity, a pitch error of the radar mount
    leaks forward speed into it (v sin(pitch)).  Small angle, one parameter: world-z velocity with a body pitch delta = a.v + delta (v x a)_y, a = third row of R (world z in the body frame); least squares.
    Measured 2026-12-04 (four Super4DR sequences): +3.5 / +3.3 / +1.9 / +4.0 deg; without it the integrated height drifts by 13-34 m (reference height range 4-11 m on the flat campus), with it 1-5 m: 3-D ATE
    canteen 7.73 -> 1.10 m, library 6.43 -> 3.57 m.  The roll is NOT estimated: it is hardly observable from forward motion (estimates -5 / +12 / +4 / +2 deg) and does not change the height drift.
    Assumption: level ground on average (a long net climb would be read as mounting pitch)."""
    ok = np.isfinite(v).all(1) & (np.linalg.norm(v[:, :2], axis=1) > min_speed)
    a = R[ok, 2, :]
    vv = v[ok]
    m = np.cross(vv, a)[:, 1]
    y = (a * vv).sum(1)
    return float(-(m @ y) / (m @ m))


def apply_mount_pitch(R, pitch: float) -> np.ndarray:
    """attitudes with the radar mount pitch removed: R @ Ry(pitch) (the body rotation acts first)"""
    c, s = np.cos(pitch), np.sin(pitch)
    return R @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def attitude(imu, t_scan, kind: str) -> np.ndarray:
    ti = imu["imu_t"]
    if kind == "ahrs":
        Rwi = Slerp(ti, Rot.from_quat(imu["imu_q"]))(np.clip(t_scan, ti[0], ti[-1])).as_matrix()
        return Rwi @ R_IC
    # gyro: integrate the raw gyro (exponential map), gravity-aligned start from the AHRS tilt, bias = mean over the first 2 s
    g = imu["imu_gyro"] - imu["imu_gyro"][: int(2 / np.median(np.diff(ti)))].mean(0)
    R = Rot.from_quat(imu["imu_q"][0]).as_matrix()
    Rs = np.empty((len(ti), 3, 3))
    Rs[0] = R
    for k in range(1, len(ti)):
        R = R @ Rot.from_rotvec(g[k - 1] * (ti[k] - ti[k - 1])).as_matrix()
        Rs[k] = R
    idx = np.clip(np.searchsorted(ti, t_scan), 0, len(ti) - 1)
    return Rs[idx] @ R_IC


def _rz(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    Z = np.zeros((len(a), 3, 3))
    Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1], Z[:, 2, 2] = c, -s, s, c, 1.0
    return Z


def gyro_heading(imu, t_scan, R_ahrs, bias_rad_s: float) -> np.ndarray:
    """heading (rad, 0 at the first scan) = integral of the vertical component of the gyro minus the bias; the vertical component is taken through the AHRS attitude"""
    ti = imu["imu_t"]
    g = np.stack([np.interp(t_scan, ti, imu["imu_gyro"][:, k]) for k in range(3)], 1) @ R_IC
    gz = np.einsum("nij,nj->ni", R_ahrs, g)[:, 2] - bias_rad_s
    return np.concatenate([[0.0], np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(t_scan))])


def map_cells(static, R, v, t, vox: float = 0.5, per_frame: int = 40, seed: int = 0) -> int:
    """number of occupied ground cells of the accumulated static points placed with attitude R (smaller = sharper map)"""
    p = integrate(R, v, t)
    rng = np.random.default_rng(seed)
    out = []
    for f, Q in enumerate(static):
        Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
        if len(Q) > per_frame:
            Q = Q[rng.choice(len(Q), per_frame, replace=False)]
        out.append(Q @ R[f].T + p[f])
    W = np.concatenate(out)[:, :2]
    return len(np.unique(np.floor(W / vox).astype(np.int64), axis=0))


def estimate_gyro_bias(imu, t, v, static, R_ahrs, search_deg_s=(-0.5, 0.5)):
    """-> bias (deg/s), cost curve [(b, cells)].  Coarse grid, then a fine grid around the minimum, then a parabola through the minimum's neighbours."""
    tilt = _rz(-np.arctan2(R_ahrs[:, 1, 0], R_ahrs[:, 0, 0])) @ R_ahrs
    yaw0 = np.arctan2(R_ahrs[0, 1, 0], R_ahrs[0, 0, 0])

    def cost(b_deg):
        return map_cells(static, _rz(yaw0 + gyro_heading(imu, t, R_ahrs, np.radians(b_deg))) @ tilt, v, t)

    curve = [(float(b), cost(b)) for b in np.arange(search_deg_s[0], search_deg_s[1] + 1e-9, 0.05)]
    b0 = min(curve, key=lambda r: r[1])[0]
    curve += [(float(b), cost(b)) for b in np.arange(b0 - 0.05, b0 + 0.05 + 1e-9, 0.01) if abs(b - b0) > 1e-9]
    curve.sort()
    fine = [r for r in curve if abs(r[0] - b0) <= 0.05 + 1e-9]
    bs, cs = np.array([r[0] for r in fine]), np.array([r[1] for r in fine], float)
    k = int(np.argmin(cs))
    lo, hi = max(0, k - 2), min(len(bs), k + 3)
    a2, a1, _ = np.polyfit(bs[lo:hi], cs[lo:hi], 2)
    b_hat = float(-a1 / (2 * a2)) if a2 > 0 else float(bs[k])
    return float(np.clip(b_hat, bs[lo], bs[hi - 1])), curve


def choose_heading(R_imu, R_bias, static, v, t):
    """label-free choice between the IMU (AHRS) heading and the bias-corrected gyro heading: the one whose accumulated static-point map has fewer occupied cells (the same objective that estimated the bias; no threshold).
    The bias fit minimises this cost over a free parameter, so it can only look better than the IMU heading when the heading really drifts."""
    c_imu, c_bias = map_cells(static, R_imu, v, t), map_cells(static, R_bias, v, t)
    return ("bias", R_bias, c_imu, c_bias) if c_bias < c_imu else ("imu", R_imu, c_imu, c_bias)


def _piecewise_bias_heading(imu, t, R_ahrs, bias_deg_s):
    """gyro heading with a bias that is constant over len(bias_deg_s) equal-duration segments of the run -> attitude (vertical axis from the AHRS tilt)"""
    tilt = _rz(-np.arctan2(R_ahrs[:, 1, 0], R_ahrs[:, 0, 0])) @ R_ahrs
    yaw0 = np.arctan2(R_ahrs[0, 1, 0], R_ahrs[0, 0, 0])
    b = np.radians(np.asarray(bias_deg_s, float))
    seg = np.minimum(((t - t[0]) / (t[-1] - t[0]) * len(b)).astype(int), len(b) - 1)
    return _rz(yaw0 + gyro_heading(imu, t, R_ahrs, b[seg])) @ tilt


def choose_heading_cv(imu, t, v, static, R_ahrs, block_s: float = 20.0, ks=(1, 2, 3, 4)):
    """label-free heading model selection by HELD-OUT map sharpness.  Candidates: the IMU (AHRS) heading, or the gyro heading with a bias that is constant over K equal segments of the run (K in ks).
    The run is cut into block_s blocks that alternate between fold A and fold B; a model is fitted on the occupied-cell count of one fold's static points and scored on the other fold's points (both directions,
    never on the points it was fitted on); score = held-out cells / the IMU heading's held-out cells, averaged over the two directions.  Rule (one standard error): the simplest model whose score is within one
    standard error (half the difference of the two directions) of the best, the IMU heading if it is within that band or if no model beats it; the chosen model is refitted on all the points.
    No reference, no threshold; fixed choices: block_s = 20 s and ks = 1..4 (not tuned).  Measured 2026-12-05 on ten Super4DR and six NTU4DRadLM sequences: experiments/phase7/heading_selection/ (scripts) and outputs/phase7/heading_selection/results/ (numbers; the per-sequence held-out scores are in fix_table.txt).
    -> (R, info)"""
    n = len(t)
    blk = ((t - t[0]) // block_s).astype(int)
    rng = np.random.default_rng(0)
    Qs = []                                                                          # the same per-frame sample as map_cells
    for Q in static:
        Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
        Qs.append(Q[rng.choice(len(Q), 40, replace=False)] if len(Q) > 40 else Q)
    folds = {"A": blk % 2 == 0, "B": blk % 2 == 1, "all": np.ones(n, bool)}
    ix = {k: np.concatenate([np.full(len(Qs[f]), f) for f in np.where(m)[0]]) for k, m in folds.items()}
    pts = {k: np.concatenate([Qs[f] for f in np.where(m)[0]]) for k, m in folds.items()}

    def cells(R, k):
        p = integrate(R, v, t)
        c = np.floor((np.einsum("nij,nj->ni", R[ix[k]], pts[k])[:, :2] + p[ix[k], :2]) / 0.5).astype(np.int64)
        return len(np.unique((c[:, 0] - c[:, 0].min()) * (int(c[:, 1].max() - c[:, 1].min()) + 1) + (c[:, 1] - c[:, 1].min())))

    def fit(K, k, start=None):
        cost = lambda bs: cells(_piecewise_bias_heading(imu, t, R_ahrs, bs), k)
        if start is None:                                                            # one constant: coarse grid, fine grid, parabola (as estimate_gyro_bias)
            curve = [(b, cost([b])) for b in np.arange(-0.5, 0.5001, 0.05)]
            b0 = min(curve, key=lambda r: r[1])[0]
            bs_ = np.arange(b0 - 0.05, b0 + 0.0501, 0.01)
            cs = np.array([cost([b]) for b in bs_])
            j = int(np.argmin(cs))
            lo, hi = max(0, j - 2), min(len(bs_), j + 3)
            a2, a1, _ = np.polyfit(bs_[lo:hi], cs[lo:hi], 2)
            start = float(np.clip(-a1 / (2 * a2) if a2 > 0 else bs_[j], bs_[lo], bs_[hi - 1]))
        if K == 1:
            return [start]
        bs, c = [start] * K, cost([start] * K)
        for _ in range(3):                                                           # coordinate descent over the segments
            for j in range(K):
                cmin, bmin = min((cost(bs[:j] + [bs[j] + d] + bs[j + 1:]), bs[j] + d) for d in np.arange(-0.08, 0.0801, 0.01))
                if cmin < c:
                    c, bs[j] = cmin, bmin
        return bs

    imu_cost = {k: cells(R_ahrs, k) for k in ("A", "B")}
    held = {"A": "B", "B": "A"}
    per_dir, start = {}, {}
    for K in ks:
        d = {}
        for k in ("A", "B"):
            bs = fit(1, k) if K == 1 else fit(K, k, start=start[k])
            if K == 1:
                start[k] = bs[0]
            d[k] = cells(_piecewise_bias_heading(imu, t, R_ahrs, bs), held[k]) / imu_cost[held[k]]
        per_dir[K] = d
    score = {K: (d["A"] + d["B"]) / 2 for K, d in per_dir.items()}
    best = min(score, key=score.get)
    se = abs(per_dir[best]["A"] - per_dir[best]["B"]) / 2
    info = {"scores": {int(K): round(float(s), 4) for K, s in score.items()}, "se_of_best": round(float(se), 4), "best_K": int(best)}
    if score[best] >= 1.0 or 1.0 <= score[best] + se:
        return R_ahrs, {**info, "heading": "imu", "bias_deg_s": None}
    K = min(K for K in ks if score[K] <= score[best] + se)
    bs = fit(K, "all", start=None if K == 1 else fit(1, "all")[0])
    return _piecewise_bias_heading(imu, t, R_ahrs, bs), {**info, "heading": f"bias_k{K}", "bias_deg_s": [round(float(b), 4) for b in bs]}


def integrate(R, v, t) -> np.ndarray:
    vw = np.einsum("nij,nj->ni", R, v)
    p = np.zeros((len(t), 3))
    dt = np.diff(t)
    for k in range(1, len(t)):
        p[k] = p[k - 1] + 0.5 * (vw[k - 1] + vw[k]) * dt[k - 1]
    return p


def reference_at(repo: Path, seq: str, t_query: np.ndarray) -> np.ndarray:
    ref = np.load(repo / f"outputs/phase65/ref_{seq}.npz")
    Rc = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T = ref["T"].copy()
    T[:, :3, :3] = T[:, :3, :3] @ Rc.T
    q = Rot.from_matrix(T[:, :3, :3])
    t = ref["t"]
    ok = (t_query >= t[0]) & (t_query <= t[-1])
    out = np.tile(np.eye(4), (len(t_query), 1, 1))
    sl = Slerp(t, q)(t_query[ok])
    out[ok, :3, :3] = sl.as_matrix()
    out[ok, :3, 3] = np.stack([np.interp(t_query[ok], t, T[:, :3, 3][:, k]) for k in range(3)], 1)
    out[~ok] = np.nan                                                   # outside the reference's time span
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--attitude", choices=("ahrs", "gyro", "gyrobias"), default="ahrs")
    ap.add_argument("--mount-tilt", choices=("none", "pitch"), default=None, help="radar mounting pitch relative to the IMU, estimated from radar + IMU (estimate_mount_pitch); default: pitch for --attitude gyrobias, none otherwise")
    ap.add_argument("--velocity", choices=("free", "prior"), default=None, help="Doppler ego-velocity: free 3-D fit, or with the ground-robot prior (ego_velocities_prior); default: prior for --attitude gyrobias, free otherwise (the Phase 2 / 6.5 results)")
    ap.add_argument("--heading", choices=("cv", "select", "bias"), default="cv", help="gyrobias only: cv = held-out model selection (choose_heading_cv: IMU heading or a gyro bias constant over 1-4 segments); select = keep the IMU heading when its map is sharper than the bias-corrected one (choose_heading); bias = always the bias-corrected heading (the earlier results)")
    ap.add_argument("--out", type=Path, default=Path("outputs/phase65"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.seq:
        radar = np.load(a.repo / f"data/super4dr_bag/{s}/radar.npz")
        imu = np.load(a.repo / f"data/super4dr_bag/{s}/lidar_imu.npz")
        t = radar["stamp"]
        static = [] if a.attitude == "gyrobias" else None
        v = (ego_velocities_prior if (a.velocity or ("prior" if a.attitude == "gyrobias" else "free")) == "prior" else ego_velocities)(radar, static)
        extra = {}
        if a.attitude == "gyrobias":
            R_ahrs = attitude(imu, t, "ahrs")
            b, curve = estimate_gyro_bias(imu, t, v, static, R_ahrs)
            tilt = _rz(-np.arctan2(R_ahrs[:, 1, 0], R_ahrs[:, 0, 0])) @ R_ahrs
            R = _rz(np.arctan2(R_ahrs[0, 1, 0], R_ahrs[0, 0, 0]) + gyro_heading(imu, t, R_ahrs, np.radians(b))) @ tilt
            extra = {"gyro_z_bias_deg_s": round(b, 4), "velocity": a.velocity or "prior"}
            if a.heading == "cv":
                R, cvinfo = choose_heading_cv(imu, t, v, static, R_ahrs)
                extra.update({"heading": cvinfo["heading"], "cv": cvinfo})
                extra["gyro_z_bias_deg_s"] = cvinfo["bias_deg_s"]                      # None when the IMU heading was kept
            elif a.heading == "select":
                which, R, c_imu, c_bias = choose_heading(R_ahrs, R, static, v, t)
                extra.update({"heading": which, "cells_imu": c_imu, "cells_bias": c_bias})
            if (a.mount_tilt or "pitch") == "pitch":
                pitch = estimate_mount_pitch(R, v)
                R = apply_mount_pitch(R, pitch)
                extra["mount_pitch_deg"] = round(float(np.degrees(pitch)), 2)
        else:
            R = attitude(imu, t, a.attitude)
        p = integrate(R, v, t)
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = R, p
        np.savez(a.out / f"rio_{s}_{a.attitude}.npz", t=t, T=T, v=v)
        m = traj_eval.evaluate(T, reference_at(a.repo, s, t))
        record = {"seq": s, "attitude": a.attitude, "frames": m["frames"], "path_m": m["path_m"], "ate_m": m["ate_m"], "rpe100_m": m["rpe_m"], "rpe100_deg": m["rpe_deg"], **extra}
        (a.out / f"rio_{s}_{a.attitude}.json").write_text(json.dumps(record))                    # the same record as the printed line, next to the trajectory (the heading chosen, the bias, the mounting pitch)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
