"""Stage 3 (GT for scoring only): caveat-closure protocol evaluation.

Design: docs/design/p5_snail_prototype.md (ADR 0010). For each variant and query:database pair:
  * Recall@1 per method at positive radius 5 / 10 / 20 m, split by the TRUE heading relation of
    the query to its nearest database keyframe (same < 45 deg, opposite > 135 deg);
  * GT-aligned 2-D geometric overlap of the query submap with its nearest database submap
    (cells 1 m and 2 m, both directions) — the descriptor-independent data check.
Label: oracle odometry (upper bound).

usage: python -I .../evaluate_suite.py --repo . --variant main --pairs q:d ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RADII = (5.0, 10.0, 20.0)


def wrap(a):
    return np.angle(np.exp(1j * a))


def overlap(a_xy, b_xy, cell):
    """Fraction of a's occupied cells also occupied by b (both already in the same frame)."""
    ka = np.unique(np.floor(a_xy / cell).astype(np.int64), axis=0)
    kb = np.unique(np.floor(b_xy / cell).astype(np.int64), axis=0)
    va = ka[:, 0] * 1_000_003 + ka[:, 1]
    vb = kb[:, 0] * 1_000_003 + kb[:, 1]
    return float(np.isin(va, vb).mean()) if len(va) else np.nan


def to_frame(xy, yaw_from, t_from, yaw_to, t_to):
    c, s = np.cos(yaw_from), np.sin(yaw_from)
    w = xy @ np.array([[c, -s], [s, c]]).T + t_from
    c, s = np.cos(yaw_to), np.sin(yaw_to)
    return (w - t_to) @ np.array([[c, -s], [s, c]])


def evaluate_pair(vdir: Path, qn: str, dn: str, n_overlap: int = 120, seed: int = 0) -> dict:
    gq, gd = np.load(vdir / qn / "keyframes_gt.npz"), np.load(vdir / dn / "keyframes_gt.npz")
    dist = np.load(vdir / f"dist_{qn}__{dn}.npz")
    dd = np.linalg.norm(gq["xy"][:, None] - gd["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(wrap(gd["yaw"][nn] - gq["yaw"])))
    out = {"queries": int(len(dd))}
    for r in RADII:
        has = dd.min(1) <= r
        cls = {"same": has & (rel < 45), "opposite": has & (rel > 135)}
        row = {f"n_{c}": int(m.sum()) for c, m in cls.items()}
        for method in dist.files:
            top1 = dist[method].argmin(1)
            hit = dd[np.arange(len(top1)), top1] <= r
            for c, m in cls.items():
                row[f"{method}|{c}"] = float(hit[m].mean()) if m.any() else None
        out[f"r{int(r)}"] = row
    # descriptor-independent overlap at the nearest database keyframe (10 m positives)
    if not (vdir / qn / "submaps.npz").exists():  # e.g. TransLoc4D variant: scans, no submaps
        return out
    sq, sd = np.load(vdir / qn / "submaps.npz"), np.load(vdir / dn / "submaps.npz")
    rng = np.random.default_rng(seed)
    has = dd.min(1) <= 10.0
    for c, m in (("same", has & (rel < 45)), ("opposite", has & (rel > 135))):
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        vals = {1.0: [], 2.0: []}
        for i in rng.choice(idx, min(n_overlap, len(idx)), replace=False):
            j = nn[i]
            a = sq["xyz"][sq["offsets"][i] : sq["offsets"][i + 1], :2].astype(float)
            b = sd["xyz"][sd["offsets"][j] : sd["offsets"][j + 1], :2].astype(float)
            a_in_b = to_frame(a, gq["yaw"][i], gq["xy"][i], gd["yaw"][j], gd["xy"][j])
            for cell in vals:
                vals[cell].append(0.5 * (overlap(a_in_b, b, cell) + overlap(b, a_in_b, cell)))
        for cell, v in vals.items():
            out[f"overlap_{c}_cell{int(cell)}m_median"] = float(np.nanmedian(v))
        out[f"overlap_{c}_n"] = int(min(n_overlap, len(idx)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    a = ap.parse_args()
    vdir = a.repo.resolve() / "outputs/p5_snail/variants" / a.variant
    res = {"label": "oracle odometry (upper bound)", "variant": a.variant}
    for pr in a.pairs:
        qn, dn = pr.split(":")
        res[pr] = evaluate_pair(vdir, qn, dn)
        r10 = res[pr]["r10"]
        meths = sorted({k.split("|")[0] for k in r10 if "|" in k})
        print(
            f"[{a.variant}] {pr}  n_same={r10['n_same']} n_opp={r10['n_opposite']}  "
            + "  ".join(
                f"{m}: {r10[m + '|same'] if r10[m + '|same'] is None else round(r10[m + '|same'], 3)}/"
                f"{r10[m + '|opposite'] if r10[m + '|opposite'] is None else round(r10[m + '|opposite'], 3)}"
                for m in meths
            ),
            flush=True,
        )
    (vdir / "evaluation_suite.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
