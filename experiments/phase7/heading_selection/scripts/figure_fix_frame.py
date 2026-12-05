"""Phase 7 figure: the held-out heading selection, before / after, on REAL frames of a Super4DR run.
For two frames at FIXED fractions of the run (no selection): the camera photo and the radar map of the +-60 s around the frame (static Doppler points) placed with three odometry versions
   original            IMU heading + free Doppler velocity
   as committed        gyro heading with the map-sharpness bias always applied, velocity prior, mounting pitch
   now                 heading chosen by held-out sharpness (IMU heading or a bias constant over 1-4 segments), velocity prior, mounting pitch
over the LiDAR reference structure.  grey = LiDAR reference, green = radar point within 1 m of it, red = farther, star = the vehicle.  Each run is aligned to the reference by one rigid motion (as in the scoring).
Bottom table: precision / recall / F at 1 m and the chance precision (the same map shifted 6 m), mean over 100 frames of the run.
usage (torch env, repo root): PYTHONPATH=. python experiments/phase7/heading_selection/scripts/figure_fix_frame.py --seq building1 --cache-orig DIR --cache-committed DIR --cache-now DIR --committed-rio FILE
(the caches are the static-point caches written by experiments/phase7/heading_selection/scripts/heldout_eval.py; --committed-rio is the odometry file of the pipeline as committed)
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[4]
_s = importlib.util.spec_from_file_location("frf", REPO / "experiments/phase7/figure_real_frame.py")
frf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(frf)
kd, tf = frf.kd, frf.tf
CROP_M = frf.CROP_M


def ntu_photo(seq: str, stamp: float) -> np.ndarray:
    """NTU4DRadLM: the RGB camera image (/rgb_cam/image_raw/compressed) closest in bag-record time to the radar stamp (the radar header stamp and the bag record time agree to well under a frame)"""
    import cv2
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    best = None
    for bag in sorted((REPO / "data/ntu4dradlm" / seq.replace("ntu_", "")).glob("*.bag")):
        with Reader(bag) as r:
            if not (r.start_time / 1e9 - 1.0 <= stamp <= r.end_time / 1e9 + 1.0):
                continue
            conns = [c for c in r.connections if c.topic == "/rgb_cam/image_raw/compressed"]
            for c, t, raw in r.messages(connections=conns):
                dt = abs(t / 1e9 - stamp)
                if best is None or dt < best[0]:
                    best = (dt, c.msgtype, bytes(raw))
                elif dt > best[0] + 1.0:
                    break
    m = ts.deserialize_ros1(best[2], best[1])
    return cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--cache-orig", type=Path, required=True)
    ap.add_argument("--cache-committed", type=Path, required=True)
    ap.add_argument("--cache-now", type=Path, required=True)
    ap.add_argument("--committed-rio", type=Path, required=True)
    ap.add_argument("--fractions", type=float, nargs=2, default=(0.5, 0.9))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    seq = a.seq
    ref = kd.lidar_structure(REPO, seq, None)
    tree = cKDTree(ref)
    tmp = REPO / f"outputs/phase65/rio_{seq}_committed.npz"                       # Run reads outputs/phase65/rio_<seq>_<tag>.npz
    shutil.copy(a.committed_rio, tmp)
    try:
        versions = [("original: IMU heading", "ahrs_free", a.cache_orig), ("as committed: bias always applied", "committed", a.cache_committed), ("now: heading chosen by held-out sharpness", "gyrobias", a.cache_now)]
        caches = {"ahrs_free": dict(np.load(a.cache_orig / f"superdr_{seq}_ahrs_free_ro.npz")), "committed": dict(np.load(a.cache_committed / f"superdr_{seq}_gyrobias_ro.npz")), "gyrobias": dict(np.load(a.cache_now / f"superdr_{seq}_gyrobias_ro.npz"))}
        runs = {tag: frf.Run(seq, caches[tag], tag, None) for _, tag, _ in versions}
    finally:
        tmp.unlink(missing_ok=True)
    final = runs["gyrobias"]
    n = len(final.t)

    def fm(f):
        cov, c = final.oracle(f), final.refp[f, :2]
        return {tag: frf.metrics(runs[tag].aligned(f), c, ref, tree, cov) for _, tag, _ in versions}

    acc = {tag: [] for _, tag, _ in versions}
    for f in np.linspace(0.05 * n, 0.95 * n, 100).astype(int):
        for tag, m in fm(f).items():
            if m is not None:
                acc[tag].append((m[1.0][0], m[1.0][1], m[1.0][2], m["chance"]))
    mean = {tag: np.nanmean(np.array(v), axis=0) for tag, v in acc.items()}
    radar = np.load(REPO / f"data/super4dr_bag/{seq}/radar.npz")
    fig = plt.figure(figsize=(20, 11.5))
    gs = fig.add_gridspec(2, 4, hspace=0.18, wspace=0.06, left=0.02, right=0.99, top=0.9, bottom=0.2)
    for k, frac in enumerate(a.fractions):
        f = int(frac * n)
        rgb = ntu_photo(seq, float(radar["stamp"][f])) if seq.startswith("ntu_") else tf.bag_images(REPO, seq, float(radar["bag_time"][f]))["rgb"]
        ax = fig.add_subplot(gs[k, 0]); ax.imshow(rgb[..., ::-1]); ax.axis("off")
        ax.set_title(f"REAL PHOTO, frame {f} ({100*frac:.0f}% of the run)", fontsize=12)
        m_all = fm(f)
        c = final.refp[f, :2]
        rm = np.abs(ref - c).max(1) < CROP_M
        for j, (lab, tag, _) in enumerate(versions):
            ax = fig.add_subplot(gs[k, 1 + j])
            ax.scatter(ref[rm, 0], ref[rm, 1], s=5, c="0.8", linewidths=0, zorder=1)
            m = m_all[tag]
            if m is not None:
                W, good = m["Wm"], m["good"]
                ax.scatter(W[~good, 0], W[~good, 1], s=2.0, c="tab:red", linewidths=0, zorder=2)
                ax.scatter(W[good, 0], W[good, 1], s=2.0, c="tab:green", linewidths=0, zorder=3)
                p, r, fs = m[1.0]
                ax.set_title(f"{lab}\nthis frame: precision {100*p:.0f}%  recall {100*r:.0f}%  F {fs:.2f}", fontsize=10)
            ax.plot(*c, "k*", ms=15, zorder=4)
            ax.set_xlim(c[0] - CROP_M, c[0] + CROP_M); ax.set_ylim(c[1] - CROP_M, c[1] + CROP_M); ax.set_aspect("equal"); ax.grid(alpha=0.25)
    rows = [f"   {lab:42s}   {100*mean[tag][0]:5.1f}%     {100*mean[tag][1]:5.1f}%    {mean[tag][2]:.3f}      {100*mean[tag][3]:.1f}%" for lab, tag, _ in versions]
    table = "whole run, mean over 100 frames (tau = 1 m)                    precision    recall     F      chance precision (map shifted 6 m)\n" + "\n".join(rows)
    fig.text(0.05, 0.14, table, fontsize=11, family="monospace", va="top", bbox=dict(boxstyle="round", fc="white", ec="0.5"))
    fig.suptitle(f"{'NTU4DRadLM' if seq.startswith('ntu_') else 'Super4DR'} {seq}: radar map of the +-{frf.WINDOW_S:.0f} s around the frame over the LiDAR structure.  grey = LiDAR reference, green = radar point within 1 m of it, red = farther, star = the vehicle", fontsize=13, y=0.97)
    out = a.out or REPO / f"outputs/phase7/heading_selection/figures/fix_frame_{seq}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=65)
    print(f"{seq}: mean over 100 frames (P / R / F at 1 m, chance P)")
    for lab, tag, _ in versions:
        print(f"   {lab:42s} P {100*mean[tag][0]:5.1f}%  R {100*mean[tag][1]:5.1f}%  F {mean[tag][2]:.3f}  chance {100*mean[tag][3]:.1f}%")
    print("saved", out)


if __name__ == "__main__":
    main()
