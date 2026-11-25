"""GT side: drift of radar_odometry.py vs ground truth, per session (evaluation only).

Translation drift (%) over path segments of L m: the odometry displacement over the segment,
rotated by the heading difference at the segment start, vs the GT displacement; 2-D.
usage: python -I .../odometry_drift.py --repo . --names snail_R_oculii ...
"""

import argparse
import json
from pathlib import Path

import numpy as np


def drift(c, L):
    p, gxy, gh = c["p"][:, :2], c["gt_xy"], c["gt_heading"]
    eh = np.arctan2(c["R"][:, 1, 0], c["R"][:, 0, 0])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gxy, axis=0), axis=1))]
    out = []
    for i in range(0, len(s), 20):
        j = np.searchsorted(s, s[i] + L)
        if j >= len(s):
            break
        a = gh[i] - eh[i]
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        out.append(np.linalg.norm(R @ (p[j] - p[i]) - (gxy[j] - gxy[i])) / L * 100)
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--names", nargs="+", required=True)
a = ap.parse_args()
for n in a.names:
    c = np.load(a.repo / f"outputs/p5_snail/cache/{n}_ro.npz")
    r = {
        f"drift_{L}m_pct": [round(float(np.median(d)), 2), round(float(np.percentile(d, 90)), 2)]
        for L in (100, 500)
        for d in [drift(c, L)]
        if d
    }
    print(json.dumps({"session": n, "frames": int(len(c["t"])), **r, "note": "[median, p90]"}))
