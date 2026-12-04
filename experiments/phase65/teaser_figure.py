"""Phase 6.5: teaser figure of the day <-> night demo from the outputs of killer_demo.py and REAL frames of the bags.

Top row: the same place by day (RGB) and by night (RGB, thermal): the night RGB is black, the thermal camera and the radar still see the structure.  The night frame is chosen inside the overlap of the two sessions,
the day frame is the day radar frame whose reference position is nearest to it (reference used for the choice only).  Bottom row (bird's eye view, reference world): the LiDAR reference (grey), the radar map of the
day session alone, of the night session alone, and the fused map of both with the structures that only the fused map holds marked.

usage: PYTHONPATH=. python experiments/phase65/teaser_figure.py --repo . --day canteen --night canteen_night --out outputs/phase65
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


def bag_images(repo: Path, seq: str, bag_time: float):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    out = {}
    with Reader(glob.glob(str(repo / f"data/super4dr_bag/{seq}/{seq}.bag"))[0]) as r:
        for topic, key in (("/camera/color/image_raw/compressed", "rgb"), ("/iray/image_raw/compressed", "thermal")):
            conns = [c for c in r.connections if c.topic == topic]
            best = None
            for c, t, raw in r.messages(connections=conns):
                dt = abs(t / 1e9 - bag_time)
                if best is None or dt < best[0]:
                    best = (dt, c, raw)
                elif dt > best[0] + 1.0:
                    break
            m = ts.deserialize_ros1(best[2], best[1].msgtype)
            im = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_UNCHANGED)
            out[key] = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
    return out


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--day", required=True)
    ap.add_argument("--night", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/phase65"))
    ap.add_argument("--bag-day", default=None, help="recording that holds the images/radar of session A (default: its name); pseudo-agents are cut from one recording")
    ap.add_argument("--bag-night", default=None)
    ap.add_argument("--off-a", type=int, default=0, help="index of agent A's first frame in the recording (pseudo-agents)")
    ap.add_argument("--off-b", type=int, default=0)
    ap.add_argument("--label-a", default="DAY")
    ap.add_argument("--label-b", default="NIGHT")
    ap.add_argument("--headline", default=None, help="title prefix")
    ap.add_argument("--fov-cache", type=Path, default=None, help="field-of-view agents (fov_agents.py caches): the agents share one vehicle, so the camera / thermal frame is shown once and the other two tiles show the radar points each agent keeps from that frame")
    a = ap.parse_args()
    bag_a, bag_b = a.bag_day or a.day, a.bag_night or a.night
    repo = a.repo.resolve()
    tag = f"{a.day}__{a.night}"
    res = json.loads((a.out / f"killer_demo_{tag}.json").read_text())
    Z = np.load(a.out / f"killer_demo_{tag}_maps.npz")
    ref, refA, refB = Z["ref"], Z["refA"], Z["refB"]
    names = [k for k in Z.files if k.startswith(("canteen", "library")) and "alone" in k] + [k for k in Z.files if k.startswith("fused")]
    day_alone, night_alone = Z[f"{a.day}_alone"], Z[f"{a.night}_alone"]
    fused_key = [k for k in Z.files if k.startswith("fused")][0]
    fused = Z[fused_key]
    # a night frame inside the overlap, its day counterpart by reference position
    rd = np.load(repo / f"data/super4dr_bag/{bag_a}/radar.npz")
    rn = np.load(repo / f"data/super4dr_bag/{bag_b}/radar.npz")
    tree = cKDTree(refA[:, :2])
    d, ia = tree.query(refB[:, :2])
    cand = np.nonzero(d < 3.0)[0]
    fB = int(cand[len(cand) // 2])
    fA = int(ia[fB])
    imgA, imgB = bag_images(repo, bag_a, float(rd["bag_time"][fA + a.off_a])), bag_images(repo, bag_b, float(rn["bag_time"][fB + a.off_b]))
    fig = plt.figure(figsize=(19, 12))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.35], hspace=0.12, wspace=0.05)
    tiles = [(f"{a.label_a}: RGB", imgA["rgb"]), (f"{a.label_a}: thermal", imgA["thermal"]), (f"{a.label_b}: RGB (mean brightness {imgB['rgb'].mean():.0f}/255)", imgB["rgb"]), (f"{a.label_b}: thermal", imgB["thermal"])]
    if a.fov_cache is not None:
        tiles = [(f"VEHICLE camera (shared by agents A and B), frame {fA}", imgA["rgb"]), ("VEHICLE thermal (same instant)", imgA["thermal"])]
    for k, (title, im) in enumerate(tiles):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(im[..., ::-1])
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    if a.fov_cache is not None:
        for k, (nm, lab, col, f) in enumerate(((a.day, a.label_a, "tab:orange", fA), (a.night, a.label_b, "tab:blue", fB))):
            z = np.load(a.fov_cache / f"superdr_{nm}_ro.npz")
            P = z["pts"][z["offsets"][f] : z["offsets"][f + 1], :2]
            ax = fig.add_subplot(gs[0, 2 + k])
            ax.scatter(-P[:, 1], P[:, 0], s=3, c=col, linewidths=0)
            ax.plot(0, 0, "k^", ms=9)
            ax.set_xlim(-90, 90); ax.set_ylim(-5, 120); ax.set_aspect("equal"); ax.grid(alpha=0.25)
            ax.set_title(f"{lab}: {len(P)} points kept, forward up", fontsize=9)
    near = lambda M: cKDTree(M).query(ref)[0] < 1.0
    single = near(day_alone) | near(night_alone)
    fus = near(fused)
    only_fused, only_single = fus & ~single, single & ~fus
    panels = [(f"LiDAR reference (grey) + {a.label_a} radar alone (orange)", day_alone, "tab:orange"), (f"LiDAR reference + {a.label_b} radar alone (blue)", night_alone, "tab:blue"), (f"LiDAR reference + FUSED {a.label_a} + {a.label_b} radar (green)", fused, "tab:green")]
    cover = Z["cover_union"]
    lim = [ref[cover, 0].min() - 10, ref[cover, 0].max() + 10, ref[cover, 1].min() - 10, ref[cover, 1].max() + 10]
    for k, (title, M, col) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        ax.scatter(ref[cover, 0], ref[cover, 1], s=1.0, c="0.75", linewidths=0)
        ax.scatter(M[:, 0], M[:, 1], s=1.5, c=col, linewidths=0)
        ax.plot(*refA[fA, :2], "k*", ms=14)
        ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect("equal"); ax.set_title(title, fontsize=11); ax.grid(alpha=0.25)
    ax = fig.add_subplot(gs[1, 3])
    cv = cover
    ax.scatter(ref[cv, 0], ref[cv, 1], s=1.0, c="0.85", linewidths=0)
    ax.scatter(ref[only_single & cv, 0], ref[only_single & cv, 1], s=6, c="tab:purple", linewidths=0, label=f"held by a single session, NOT by the fused map ({int((only_single & cv).sum())} voxels)")
    ax.scatter(ref[only_fused & cv, 0], ref[only_fused & cv, 1], s=6, c="red", linewidths=0, label=f"held ONLY by the fused map ({int((only_fused & cv).sum())} voxels)")
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect("equal"); ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)
    ax.set_title("reference structure within 1 m of a map: fused vs single sessions", fontsize=11)
    f = res["fscore"]["union"]
    best_single = max(f[f"{a.day} alone"]["tau1.0"]["fscore"], f[f"{a.night} alone"]["tau1.0"]["fscore"])
    fused_f = f[[k for k in f if k.startswith("fused")][0]]["tau1.0"]["fscore"]
    head = a.headline or f"Day <-> night, same place (Super4DR {a.day})"
    fig.suptitle(f"{head}: F-score at 1 m vs LiDAR reference, union of coverage: best single {best_single:.3f}, fused {fused_f:.3f}", fontsize=14, y=0.955)
    out = a.out / f"teaser_{tag}.png"
    fig.savefig(out, dpi=85, bbox_inches="tight")
    print("saved", out, "| night frame", fB, "day frame", fA, "| reference distance %.1f m" % d[fB])


if __name__ == "__main__":
    main()
