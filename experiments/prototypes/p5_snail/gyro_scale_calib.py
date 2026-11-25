"""GT-free gyro scale calibration from radar scan registration (pre-registered in
docs/design/p5_snail_prototype.md). Uses only radar_odometry.py output (Doppler-inlier static points
per scan + gyro-integrated rotation); no ground truth in the estimate.

NEGATIVE RESULT (2026-11-25), kept as a diagnostic: single-start ICP tracks its init; multi-start fixes
most of that, but against the SNAIL reference the radar ICP yaw itself reads 0.977-0.981 of true while
the gyro reads 1.0006 -> radar angular scale is confounded with gyro scale; not usable as a gyro
calibrator. (NTU drift root cause was VectorNav bias wander; see radar_odometry.py.)

For scan pairs (k, k+DELTA) while turning, 2-D trimmed point-to-point ICP on the static points (BEV)
gives a yaw increment independent of the gyro scale; s = yaw_icp / yaw_gyro.

usage: python -I .../gyro_scale_calib.py --repo . --name ntu_loop3_oculii
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DELTA, MIN_TURN_DEG, ITERS, TRIM, MAX_D, STEP = 12, 5.0, 30, 0.8, 2.0, 3
START_SPREAD = np.linspace(-0.3, 0.3, 13)  # single-start ICP was shown init-biased (s tracks the init)


def _load_mod(path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def icp2d(src, dst, yaw0, t0):
    """Trimmed point-to-point ICP aligning src into dst frame: x_dst = R(yaw) x_src + t."""
    tree = cKDTree(dst)
    yaw, t = yaw0, t0.copy()
    for _ in range(ITERS):
        s = src @ rot2(yaw).T + t
        d, j = tree.query(s, distance_upper_bound=MAX_D)
        ok = np.isfinite(d)
        if ok.sum() < 20:
            return None
        keep = ok & (d <= np.quantile(d[ok], TRIM))
        a, b = src[keep], dst[j[keep]]
        ma, mb = a.mean(0), b.mean(0)
        H = (a - ma).T @ (b - mb)
        yaw_new = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        t_new = mb - rot2(yaw_new) @ ma
        if abs(yaw_new - yaw) < 1e-6 and np.linalg.norm(t_new - t) < 1e-5:
            yaw, t = yaw_new, t_new
            break
        yaw, t = yaw_new, t_new
    d, _ = tree.query(src @ rot2(yaw).T + t)
    return yaw, float(np.mean(np.minimum(d, MAX_D) ** 2))  # fixed truncated cost, comparable across starts


def icp_multistart(src, dst, yaw_c, t0):
    """Global over the start set: ICP from yaw_c*(1+e), e in START_SPREAD; keep the lowest truncated cost."""
    best = None
    for e in START_SPREAD:
        r = icp2d(src, dst, yaw_c * (1 + e), t0)
        if r is not None and (best is None or r[1] < best[1]):
            best = r
    return None if best is None else best[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init-scale", type=float, default=1.0, help="diagnostic: scale the gyro yaw used as ICP init")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    o = np.load(a.repo / f"outputs/p5_snail/odometry/odom_{a.name}.npz")
    R, p, pts, off = o["R"], o["p"], o["pts"], o["offsets"]
    yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    gyaw = None
    if a.name.startswith("snail"):
        mo = _load_mod(Path(__file__).resolve().parent / "make_odom_cache.py")
        valid, _, gh = mo.gt_snail(a.repo.resolve(), a.name.split("_")[1], o["t"])
        gyaw = np.where(valid, np.unwrap(gh), np.nan)
    ratios, pairs, icp_vs_gt, gyro_vs_gt = [], [], [], []
    for k in range(0, len(R) - DELTA, STEP):
        j = k + DELTA
        dyaw_g = yaw[j] - yaw[k]
        if abs(np.degrees(dyaw_g)) < MIN_TURN_DEG:
            continue
        A, B = pts[off[k]:off[k + 1], :2], pts[off[j]:off[j + 1], :2]
        if len(A) < 50 or len(B) < 50:
            continue
        # odometry relative pose of scan k expressed in scan j's frame (2-D), as initialisation
        t0 = rot2(-yaw[j]) @ (p[k, :2] - p[j, :2])
        yi = icp_multistart(A.astype(float), B.astype(float), (yaw[k] - yaw[j]) * a.init_scale, t0)
        if yi is None:
            continue
        dyaw_i = -yi  # rotation of the sensor from k to j
        ratios.append(dyaw_i / dyaw_g)
        pairs.append((dyaw_g, dyaw_i))
        if gyaw is not None and np.isfinite(gyaw[k]) and np.isfinite(gyaw[j]):
            dg = gyaw[j] - gyaw[k]
            icp_vs_gt.append(dyaw_i / dg)
            gyro_vs_gt.append(dyaw_g / dg)
    r, P = np.array(ratios), np.array(pairs)
    s_ls = float((P[:, 0] @ P[:, 1]) / (P[:, 0] @ P[:, 0]))
    rep = dict(session=a.name, init_scale=a.init_scale, pairs=int(len(r)), scale_median=round(float(np.median(r)), 4),
               scale_iqr=[round(float(x), 4) for x in np.percentile(r, [25, 75])], scale_ls=round(s_ls, 4))
    if icp_vs_gt:  # instrument validity (SNAIL reference trajectory): both must be ~1.00
        rep |= dict(icp_over_gt_median=round(float(np.median(icp_vs_gt)), 4),
                    gyro_over_gt_median=round(float(np.median(gyro_vs_gt)), 4))
    (a.repo / f"outputs/p5_snail/odometry/gyro_scale_{a.name}{a.tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
