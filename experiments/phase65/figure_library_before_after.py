"""Phase 6.5 figure, the layout of the teaser (real RGB / thermal frames on top, radar maps over the LiDAR reference below) for the library day / night pair, BEFORE and AFTER the association fix.

Needs (run from the repo root, torch env):
  outputs/phase65_persession_local/library_sessions_maps.npz        <- experiments/phase65/library_sessions_maps.py   (per-session placed radar maps, BEFORE = Phase 6 rule forced at support 6, AFTER = vote + local drift field)
  outputs/phase65_sens/library_dn/ , outputs/phase65_persession_local/library_dn/   <- killer_demo.py (maps over the reference, scores)
Colours: grey = LiDAR reference (truth), orange = radar map of the DAY run, blue = radar map of the NIGHT run (drives the road the other way), green = the fused map (day + night).
Fourth column: reference structure within 1 m of a map: red = held ONLY by the fused map, purple = held by a single session but LOST by the fused map.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(".").resolve()
spec = importlib.util.spec_from_file_location("tf", REPO / "experiments/phase65/teaser_figure.py")
tf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tf)

FRAME_DAY, FRAME_NIGHT = 1617, 893                         # same place, opposite directions (the frames of the earlier library teaser)
OUT = REPO / "outputs/phase65_persession_local/library_before_after_teaser.png"


def main() -> None:
    rd = np.load(REPO / "data/super4dr_bag/library/radar.npz")
    rn = np.load(REPO / "data/super4dr_bag/library_night/radar.npz")
    img_d = tf.bag_images(REPO, "library", float(rd["bag_time"][FRAME_DAY]))
    img_n = tf.bag_images(REPO, "library_night", float(rn["bag_time"][FRAME_NIGHT]))
    M = np.load(REPO / "outputs/phase65_persession_local/library_sessions_maps.npz")
    rows = [("BEFORE: old association (Phase 6 rule)\nforced placement, it declines to fuse", "before", REPO / "outputs/phase65_sens/library_dn"),
            ("AFTER: vote-based association\n+ local drift field", "after", REPO / "outputs/phase65_persession_local/library_dn")]
    fig = plt.figure(figsize=(21, 19))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.75, 1.3, 1.3], hspace=0.2, wspace=0.07)
    for k, (title, im) in enumerate([("DAY: RGB (real photo)", img_d["rgb"]), ("DAY: thermal", img_d["thermal"]),
                                     (f"NIGHT, same place from the opposite direction: RGB (mean brightness {img_n['rgb'].mean():.0f}/255)", img_n["rgb"]), ("NIGHT: thermal", img_n["thermal"])]):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(im[..., ::-1])
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    for r, (label, key, d) in enumerate(rows, start=1):
        Z = np.load(d / "killer_demo_library__library_night_maps.npz")
        J = json.loads((d / "killer_demo_library__library_night.json").read_text())
        F = {k.split(":")[0]: v["tau1.0"] for k, v in J["fscore"]["union"].items()}
        ate = J["ate_m"]
        night_err = [v for k, v in ate.items() if k.startswith("placement")][0]["library_night"]
        ref, cover = Z["ref"], Z["cover_union"]
        lim = [ref[cover, 0].min() - 10, ref[cover, 0].max() + 10, ref[cover, 1].min() - 10, ref[cover, 1].max() + 10]
        day, night = M[f"{key}_day"], M[f"{key}_night"]
        fused = np.concatenate([day, night])
        panels = [(day, "tab:orange", f"DAY radar map alone (orange)\nF-score at 1 m: {F['library alone']['fscore']:.3f}"),
                  (night, "tab:blue", f"NIGHT radar map placed in the day frame (blue)\nplacement error of the night run: {night_err:.1f} m"),
                  (fused, "tab:green", f"FUSED day + night (green)\nF-score at 1 m: {F['fused']['fscore']:.3f}  (day alone {F['library alone']['fscore']:.3f}, oracle {F['oracle (reference poses)']['fscore']:.3f})")]
        for c, (pts, col, ttl) in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            ax.scatter(ref[cover, 0], ref[cover, 1], s=1.0, c="0.78", linewidths=0)
            ax.scatter(pts[:, 0], pts[:, 1], s=1.8, c=col, linewidths=0)
            ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.set_title(ttl, fontsize=10)
            if c == 0:
                ax.set_ylabel(label, fontsize=12, fontweight="bold")
        near = lambda P: cKDTree(P).query(ref)[0] < 1.0
        single = near(Z["library_alone"]) | near(Z["library_night_alone"])                        # best-case single sessions (each aligned to the reference by itself)
        fus = near(fused)
        only_f, lost = fus & ~single & cover, single & ~fus & cover
        ax = fig.add_subplot(gs[r, 3])
        ax.scatter(ref[cover, 0], ref[cover, 1], s=1.0, c="0.85", linewidths=0)
        ax.scatter(ref[lost, 0], ref[lost, 1], s=6, c="tab:purple", linewidths=0, label=f"held by a single session, LOST by the fused map ({int(lost.sum())})")
        ax.scatter(ref[only_f, 0], ref[only_f, 1], s=6, c="red", linewidths=0, label=f"held ONLY by the fused map ({int(only_f.sum())})")
        ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.legend(loc="upper right", fontsize=8)
        ax.set_title("reference structure within 1 m of a map:\nfused vs the best single session", fontsize=10)
    fig.suptitle("Super4DR library, day run + night run (the night run drives the road the other way), real data, scored against the LiDAR reference: before and after the association fix", fontsize=14, y=0.925)
    fig.savefig(OUT, dpi=70, bbox_inches="tight")
    print("saved", OUT)


if __name__ == "__main__":
    main()
