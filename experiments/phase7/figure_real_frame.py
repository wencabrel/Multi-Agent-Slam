"""Phase 7 figure: the performance on REAL frames, before and after.  For a real frame of a Super4DR day run: the camera / thermal photo, and the radar map built from the static points of the +-WINDOW_S seconds around it, placed with
the poses of (BEFORE) the original pipeline = IMU heading + free Doppler velocity, and (AFTER) the final pipeline = heading fix + ground-robot velocity prior + mounting pitch, over the LiDAR reference structure.
Every radar point is coloured: green = within 1 m of the LiDAR structure, red = farther.  Each trajectory is aligned to the reference by one rigid motion for the whole run (as in the scoring).
Frames are taken at FIXED fractions of the run (no selection); the share of green points is also averaged over ~100 frames of the run.  The LiDAR reference is used for the alignment and the colouring only.

usage (torch env, repo root): PYTHONPATH=. python experiments/phase7/figure_real_frame.py --seq canteen --maps outputs/phase65_persession_local/canteen_dn --cache <dir with superdr_<seq>_ro.npz> [--fractions 0.5 0.9]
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
WINDOW_S, CROP_M, BAND, PER_FRAME = 60.0, 75.0, (-0.4, 3.0), 60


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


rio = _load(REPO / "experiments/phase65/radar_inertial_odometry.py", "rio")
tf = _load(REPO / "experiments/phase65/teaser_figure.py", "teaser_figure")


def umeyama(src, dst):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, cd - R @ cs


class Variant:
    def __init__(self, label, rio_file, cache, seq):
        z = np.load(REPO / rio_file)
        self.label, self.T = label, z["T"]
        self.t = z["t"]
        ref = rio.reference_at(REPO, seq, self.t)
        self.ok = np.isfinite(ref[:, 0, 0])
        self.R2, self.t2 = umeyama(self.T[self.ok, :2, 3], ref[self.ok, :2, 3])          # one rigid alignment of the whole run
        self.cache = cache
        self.ref_xy = ref[:, :2, 3]

    def local_map(self, f, rng):
        """world xy of the static points of the frames within +-WINDOW_S of frame f, in the reference frame"""
        lo, hi = np.searchsorted(self.t, [self.t[f] - WINDOW_S, self.t[f] + WINDOW_S])
        pts, off = self.cache["pts"], self.cache["offsets"]
        out = []
        for g in range(lo, min(hi, len(off) - 1)):
            Q = pts[off[g]:off[g + 1], :3]
            Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
            if len(Q) > PER_FRAME:
                Q = Q[rng.choice(len(Q), PER_FRAME, replace=False)]
            out.append((Q @ self.T[g, :3, :3].T + self.T[g, :3, 3])[:, :2])
        W = np.concatenate(out)
        return W @ self.R2.T + self.t2

    def position(self, f):
        return self.T[f, :2, 3] @ self.R2.T + self.t2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--maps", type=Path, required=True, help="killer_demo output dir holding the *_maps.npz (reference voxels)")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--before", default=None)
    ap.add_argument("--after", default=None)
    ap.add_argument("--fractions", type=float, nargs=2, default=(0.5, 0.9))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    seq = a.seq
    ref = np.load(next(a.maps.glob("*_maps.npz")))["ref"]
    tree = cKDTree(ref)
    cache = dict(np.load(a.cache / f"superdr_{seq}_ro.npz"))
    V = [Variant("BEFORE: IMU heading, free velocity", a.before or f"outputs/phase65/rio_{seq}_ahrs_free.npz", cache, seq),
         Variant("AFTER: final pipeline", a.after or f"outputs/phase65/rio_{seq}_gyrobias.npz", cache, seq)]
    radar = np.load(REPO / f"data/super4dr_bag/{seq}/radar.npz")
    n = len(V[0].t)
    # share of points within 1 m of the LiDAR structure, over ~100 frames of the run
    rng = np.random.default_rng(0)
    frames_eval = np.linspace(0.05 * n, 0.95 * n, 100).astype(int)
    shares = {v.label: [] for v in V}
    for f in frames_eval:
        for v in V:
            W = v.local_map(f, rng)
            c = v.position(f)
            m = np.abs(W - c).max(1) < CROP_M
            shares[v.label].append(float((tree.query(W[m])[0] < 1.0).mean()) if m.any() else np.nan)
    mean_share = {k: float(np.nanmean(x)) for k, x in shares.items()}
    print("share of radar points within 1 m of the LiDAR structure, mean over 100 frames:", {k.split(":")[0]: round(v, 3) for k, v in mean_share.items()})
    fig = plt.figure(figsize=(22, 13.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.8, 1.6], hspace=0.12, wspace=0.08)
    for k, frac in enumerate(a.fractions):
        f = int(frac * n)
        imgs = tf.bag_images(REPO, seq, float(radar["bag_time"][f]))
        ax = fig.add_subplot(gs[0, 2 * k]); ax.imshow(imgs["rgb"][..., ::-1]); ax.set_title(f"REAL PHOTO, frame {f} ({100*frac:.0f}% of the run, t = {V[0].t[f]-V[0].t[0]:.0f} s)", fontsize=12); ax.axis("off")
        ax = fig.add_subplot(gs[0, 2 * k + 1]); ax.imshow(imgs["thermal"][..., ::-1]); ax.set_title("thermal camera, same instant", fontsize=12); ax.axis("off")
        for j, v in enumerate(V):
            ax = fig.add_subplot(gs[1, 2 * k + j])
            W, c = v.local_map(f, np.random.default_rng(0)), v.position(f)
            m = np.abs(W - c).max(1) < CROP_M
            rm = np.abs(ref - c).max(1) < CROP_M
            good = tree.query(W[m])[0] < 1.0
            ax.scatter(ref[rm, 0], ref[rm, 1], s=5, c="0.8", linewidths=0, zorder=1)
            ax.scatter(W[m][~good, 0], W[m][~good, 1], s=2.0, c="tab:red", linewidths=0, zorder=2)
            ax.scatter(W[m][good, 0], W[m][good, 1], s=2.0, c="tab:green", linewidths=0, zorder=3)
            ax.plot(*c, "k*", ms=16, zorder=4)
            ax.set_xlim(c[0] - CROP_M, c[0] + CROP_M); ax.set_ylim(c[1] - CROP_M, c[1] + CROP_M); ax.set_aspect("equal"); ax.grid(alpha=0.25)
            ax.set_title(f"{v.label}\nthis frame: {100*good.mean():.0f}% green | whole run (100 frames): {100*mean_share[v.label]:.0f}%", fontsize=11)
    fig.suptitle(f"Super4DR {seq} (day), real frames: radar map of the +-{WINDOW_S:.0f} s around the frame over the LiDAR structure.  grey = LiDAR reference, green = radar point within 1 m of it, red = farther, star = the vehicle", fontsize=13, y=0.94)
    out = a.out or REPO / f"outputs/phase7/real_frame_{seq}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=70, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
