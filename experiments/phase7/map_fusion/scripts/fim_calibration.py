"""Phase 7 / radar FIM: the sensor noise (sigma_r, sigma_az) that docs/design/radar_fim.md says to take from repeat-pass scatter when no datasheet value is used.

Static points of frames f and f+LAG (LAG frames apart, ~0.2 s) are brought into one frame by the radar-inertial odometry; each point of f is paired with its nearest neighbour of f+LAG within GATE_M;
the pair residual is split into the RANGE direction and the CROSS-RANGE direction of the point (in the sensor frame of f), binned by range.  Two independent measurements of the same surface
point differ by sqrt(2) sigma, so  sigma_r = std(range residual)/sqrt 2  and  sigma_az = std(cross-range residual)/(sqrt 2 * r).  Nearest-neighbour pairing truncates the residuals (a pair is kept only when
it is close), so the estimates are LOWER bounds on the noise, and the odometry error over LAG frames (a few cm) is included.  Robust spread = 1.4826 x MAD.  Outputs the fitted sigma_r, sigma_az
and the share of range bins where sigma_az*r is flat or not, plus a dependence on the RCS column (power) of the point.

usage (repo root): PYTHONPATH=. python experiments/phase7/map_fusion/scripts/fim_calibration.py --cache outputs/phase7/regenerate/work/superdr_gyrovel2 --seq library canteen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

LAG, GATE_M, RANGE_BINS = 3, 1.5, (3, 8, 15, 25, 40, 70)
MAD = 1.4826


def residuals(z, lag=LAG, gate=GATE_M, step=2):
    pts, off, R, p = z["pts"], z["offsets"], z["R"], z["p"]
    rr, tt, rcs = [], [], []
    for f in range(0, len(R) - lag, step):
        a, b = pts[off[f]:off[f + 1]], pts[off[f + lag]:off[f + lag + 1]]
        if len(a) < 20 or len(b) < 20:
            continue
        wa, wb = a[:, :3] @ R[f].T + p[f], b[:, :3] @ R[f + lag].T + p[f + lag]
        d, j = cKDTree(wb).query(wa, distance_upper_bound=gate)
        m = np.isfinite(d)
        if not m.any():
            continue
        r_vec = wb[j[m]] - wa[m]
        u = a[m, :3] / np.linalg.norm(a[m, :3], axis=1, keepdims=True)           # range direction in the sensor frame of f
        r_vec_s = r_vec @ R[f]                                                    # residual in the sensor frame of f
        rng_res = np.einsum("ij,ij->i", r_vec_s, u)
        cross = r_vec_s - rng_res[:, None] * u
        az_dir = np.stack([-u[:, 1], u[:, 0], np.zeros(len(u))], 1)
        az_dir /= np.maximum(np.linalg.norm(az_dir, axis=1, keepdims=True), 1e-9)
        rr.append(np.c_[np.linalg.norm(a[m, :3], axis=1), rng_res, np.einsum("ij,ij->i", cross, az_dir), cross[:, 2]])
        rcs.append(a[m, 3])
    return np.concatenate(rr), np.concatenate(rcs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/phase7/map_fusion/results/fim_calibration.json"))
    a = ap.parse_args()
    R_all, C_all = [], []
    for s in a.seq:
        r, c = residuals(np.load(a.cache / f"superdr_{s}_ro.npz"))
        R_all.append(r); C_all.append(c)
    D, C = np.concatenate(R_all), np.concatenate(C_all)
    rows = []
    for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:]):
        m = (D[:, 0] >= lo) & (D[:, 0] < hi)
        if m.sum() < 500:
            continue
        r_mid = float(np.median(D[m, 0]))
        sr = MAD * np.median(np.abs(D[m, 1] - np.median(D[m, 1]))) / np.sqrt(2)
        sa = MAD * np.median(np.abs(D[m, 2] - np.median(D[m, 2]))) / np.sqrt(2)
        se = MAD * np.median(np.abs(D[m, 3] - np.median(D[m, 3]))) / np.sqrt(2)
        rows.append({"range_bin_m": [lo, hi], "n_pairs": int(m.sum()), "median_range_m": round(r_mid, 1), "sigma_r_m": round(float(sr), 3), "sigma_cross_az_m": round(float(sa), 3), "sigma_az_deg": round(float(np.degrees(sa / r_mid)), 3), "sigma_cross_el_m": round(float(se), 3)})
    sr_all = float(np.median([r["sigma_r_m"] for r in rows]))
    saz_all = float(np.median([np.radians(r["sigma_az_deg"]) for r in rows]))
    qs = np.quantile(C, [0, 1 / 3, 2 / 3, 1])
    rcs_rows = []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (C >= lo) & (C <= hi) & (D[:, 0] > 8) & (D[:, 0] < 40)
        rcs_rows.append({"rcs_range": [round(float(lo), 1), round(float(hi), 1)], "n": int(m.sum()),
                         "sigma_r_m": round(float(MAD * np.median(np.abs(D[m, 1] - np.median(D[m, 1]))) / np.sqrt(2)), 3),
                         "sigma_cross_az_m": round(float(MAD * np.median(np.abs(D[m, 2] - np.median(D[m, 2]))) / np.sqrt(2)), 3)})
    out = {"sequences": a.seq, "lag_frames": LAG, "gate_m": GATE_M, "by_range": rows, "sigma_r_m_median": round(sr_all, 3), "sigma_az_rad_median": round(saz_all, 5), "sigma_az_deg_median": round(float(np.degrees(saz_all)), 3), "by_rcs_tercile_8_40m": rcs_rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
