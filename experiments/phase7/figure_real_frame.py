"""Phase 7 figure: performance on REAL frames, step by step.  For a real frame of a Super4DR run: the camera / thermal photo, and the radar map built from the static points of the +-WINDOW_S seconds around it, placed with the
poses of four odometry versions (IMU heading + free Doppler velocity; + heading fix; + ground-robot velocity prior; + mounting pitch = the final pipeline), over the LiDAR reference structure.
Colour: green = a radar point within 1 m of the LiDAR structure, red = farther.  Each trajectory is aligned to the reference by one rigid motion for the whole run (as in the scoring).

Metrics per frame and averaged over ~100 frames of the run, in a crop of +-CROP_M around the vehicle (the LiDAR reference is used for the alignment, the colouring and the scores only):
  precision  share of the radar points within tau of the LiDAR structure
  recall     share of the LiDAR structure within tau of a radar point, counted only where the radar could see: reference voxels within COVER_M of the ORACLE local map (radar points placed with the reference poses),
             the protocol of the whole-map scores (killer_demo.py)
  F          2PR/(P+R);  chance = the precision of the SAME map shifted by CHANCE_SHIFT_M in a random direction (how lenient the 1 m tolerance is on this dense reference)
Frames are taken at FIXED fractions of the run (no selection).  Night sequences: the reference is the night LiDAR run moved into the day world (the same registration as the demo).

usage (torch env, repo root): PYTHONPATH=. python experiments/phase7/figure_real_frame.py --seq canteen --maps outputs/phase65_persession_local/canteen_dn --cache <dir with superdr_<seq>_ro.npz>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
WINDOW_S, CROP_M, BAND, PER_FRAME, COVER_M, VOX, CHANCE_SHIFT_M = 60.0, 75.0, (-0.4, 3.0), 60, 12.0, 0.5, 6.0
VERSIONS = [("IMU heading, free velocity", "ahrs_free"), ("+ heading fix", "gyrobias_free"), ("+ velocity prior", "gyrobias_vel"), ("+ mounting pitch (final)", "gyrobias")]


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


rio = _load(REPO / "experiments/phase65/radar_inertial_odometry.py", "rio")
tf = _load(REPO / "experiments/phase65/teaser_figure.py", "teaser_figure")
kd = _load(REPO / "experiments/phase65/killer_demo.py", "killer_demo")
from core.consensus.trajectory_pgo import compose, inverse  # noqa: E402


def umeyama(src, dst):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, cd - R @ cs


class Run:
    def __init__(self, seq: str, cache: dict, tag: str, to_day):
        z = np.load(REPO / f"outputs/phase65/rio_{seq}_{tag}.npz")
        self.T, self.t, self.cache = z["T"], z["t"], cache
        self.refp = kd.ref_pose_at(REPO, seq, self.t, to_day)                         # (x, y, theta) of the radar frame in the reference world
        self.ok = np.isfinite(rio.reference_at(REPO, seq, self.t)[:, 0, 0])
        self.R2, self.t2 = umeyama(self.T[self.ok, :2, 3], self.refp[self.ok, :2])    # one rigid alignment of the whole run

    def odo_xy(self, f):
        """world xy (odometry frame) of the static points of the frames within +-WINDOW_S of frame f, and the frame index of every point"""
        lo, hi = np.searchsorted(self.t, [self.t[f] - WINDOW_S, self.t[f] + WINDOW_S])
        pts, off = self.cache["pts"], self.cache["offsets"]
        rng = np.random.default_rng(0)
        out, idx = [], []
        for g in range(lo, min(hi, len(off) - 1)):
            Q = pts[off[g]:off[g + 1], :3]
            Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
            if len(Q) > PER_FRAME:
                Q = Q[rng.choice(len(Q), PER_FRAME, replace=False)]
            out.append((Q @ self.T[g, :3, :3].T + self.T[g, :3, 3])[:, :2])
            idx.append(np.full(len(Q), g))
        return np.concatenate(out), np.concatenate(idx)

    def aligned(self, f):
        W, _ = self.odo_xy(f)
        return W @ self.R2.T + self.t2

    def oracle(self, f):
        """the same points placed with the REFERENCE poses (planar SE(2) per frame, as killer_demo.oracle)"""
        W, idx = self.odo_xy(f)
        out = np.empty_like(W)
        for g in np.unique(idx):
            pose = np.array([self.T[g, 0, 3], self.T[g, 1, 3], np.arctan2(self.T[g, 1, 0], self.T[g, 0, 0])])
            G = compose(self.refp[g], inverse(pose))
            m = idx == g
            out[m] = kd.place_xy(W[m], G)
        return out


def metrics(W, c, ref, tree_ref, cov_pts, taus=(0.5, 1.0)):
    """precision / recall / F at each tau, the chance precision, for the radar map W around the vehicle position c"""
    m = np.abs(W - c).max(1) < CROP_M
    rm = np.abs(ref - c).max(1) < CROP_M
    Wm = W[m]
    if len(Wm) < 50 or not rm.any():
        return None
    d_ref = tree_ref.query(Wm)[0]
    vox = np.unique(np.floor(Wm / VOX).astype(np.int64), axis=0) * VOX + VOX / 2
    cm = np.abs(cov_pts - c).max(1) < CROP_M
    seen = ref[rm][cKDTree(cov_pts[cm]).query(ref[rm])[0] < COVER_M] if cm.any() else ref[rm][:0]
    d_rad = cKDTree(vox).query(seen)[0] if len(seen) else np.array([])
    rng = np.random.default_rng(int(abs(c[0] * 1000 + c[1])) % (2**31))
    ang = rng.uniform(0, 2 * np.pi)
    chance = float((tree_ref.query(Wm + CHANCE_SHIFT_M * np.array([np.cos(ang), np.sin(ang)]))[0] < 1.0).mean())
    out = {"chance": chance, "good": d_ref < 1.0, "Wm": Wm}
    for tau in taus:
        p = float((d_ref < tau).mean())
        r = float((d_rad < tau).mean()) if len(d_rad) else np.nan
        out[tau] = (p, r, 2 * p * r / (p + r) if p + r > 0 and np.isfinite(r) else np.nan)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--maps", type=Path, required=True, help="killer_demo output dir holding the *_maps.npz (the reference voxels, in the day world)")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--fractions", type=float, nargs=2, default=(0.5, 0.9))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    seq = a.seq
    ref = np.load(next(a.maps.glob("*_maps.npz")))["ref"]
    tree_ref = cKDTree(ref)
    to_day = kd.night_to_day_per_scan(REPO, seq)[0] if seq.endswith("_night") else None
    cache = dict(np.load(a.cache / f"superdr_{seq}_ro.npz"))
    runs = [Run(seq, cache, tag, to_day) for _, tag in VERSIONS]
    final = runs[-1]
    n = len(final.t)

    def frame_metrics(f):
        c = final.refp[f, :2]
        cov = final.oracle(f)
        return {lab: metrics(r.aligned(f), c, ref, tree_ref, cov) for (lab, _), r in zip(VERSIONS, runs)}

    frames_eval = np.linspace(0.05 * n, 0.95 * n, 100).astype(int)
    acc = {lab: [] for lab, _ in VERSIONS}
    for f in frames_eval:
        for lab, m in frame_metrics(f).items():
            if m is not None:
                acc[lab].append((m[1.0][0], m[1.0][1], m[1.0][2], m[0.5][2], m["chance"]))
    mean = {lab: np.nanmean(np.array(v), axis=0) for lab, v in acc.items()}
    print(f"{seq}: mean over {len(frames_eval)} frames  (precision / recall / F at 1 m, F at 0.5 m, chance precision)")
    for lab, v in mean.items():
        print(f"   {lab:32s} P {100*v[0]:5.1f}%  R {100*v[1]:5.1f}%  F {v[2]:.3f}  F@0.5 m {v[3]:.3f}  chance P {100*v[4]:.1f}%")
    radar = np.load(REPO / f"data/super4dr_bag/{seq}/radar.npz")
    fig = plt.figure(figsize=(22, 20))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.75, 1.5, 1.5], hspace=0.2, wspace=0.08)
    for k, frac in enumerate(a.fractions):
        f = int(frac * n)
        imgs = tf.bag_images(REPO, seq, float(radar["bag_time"][f]))
        ax = fig.add_subplot(gs[0, 2 * k]); ax.imshow(imgs["rgb"][..., ::-1]); ax.set_title(f"REAL PHOTO, frame {f} ({100*frac:.0f}% of the run, t = {final.t[f]-final.t[0]:.0f} s)", fontsize=12); ax.axis("off")
        ax = fig.add_subplot(gs[0, 2 * k + 1]); ax.imshow(imgs["thermal"][..., ::-1]); ax.set_title("thermal camera, same instant", fontsize=12); ax.axis("off")
        fm = frame_metrics(f)
        c = final.refp[f, :2]
        rm = np.abs(ref - c).max(1) < CROP_M
        for j, (lab, _) in enumerate(VERSIONS):
            m = fm[lab]
            ax = fig.add_subplot(gs[1 + k, j])
            ax.scatter(ref[rm, 0], ref[rm, 1], s=5, c="0.8", linewidths=0, zorder=1)
            if m is not None:
                W, good = m["Wm"], m["good"]
                ax.scatter(W[~good, 0], W[~good, 1], s=2.0, c="tab:red", linewidths=0, zorder=2)
                ax.scatter(W[good, 0], W[good, 1], s=2.0, c="tab:green", linewidths=0, zorder=3)
                p, r, fs = m[1.0]
                ax.set_title(f"{lab}\nthis frame: precision {100*p:.0f}%  recall {100*r:.0f}%  F {fs:.2f}", fontsize=10)
            ax.plot(*c, "k*", ms=15, zorder=4)
            ax.set_xlim(c[0] - CROP_M, c[0] + CROP_M); ax.set_ylim(c[1] - CROP_M, c[1] + CROP_M); ax.set_aspect("equal"); ax.grid(alpha=0.25)
    table = "whole run, mean over 100 frames (tau = 1 m)      precision    recall     F      F at 0.5 m   chance precision (map shifted 6 m)\n" + "\n".join(
        f"   {lab:32s}      {100*v[0]:5.1f}%     {100*v[1]:5.1f}%    {v[2]:.3f}     {v[3]:.3f}          {100*v[4]:.1f}%" for lab, v in mean.items())
    fig.text(0.13, 0.045, table, fontsize=11, family="monospace", va="top", bbox=dict(boxstyle="round", fc="white", ec="0.5"))
    fig.suptitle(f"Super4DR {seq}, real frames: radar map of the +-{WINDOW_S:.0f} s around the frame over the LiDAR structure.  grey = LiDAR reference, green = radar point within 1 m of it, red = farther, star = the vehicle", fontsize=13, y=0.93)
    out = a.out or REPO / f"outputs/phase7/real_frame_{seq}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=65, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
