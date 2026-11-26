"""Stage 1b (pose side): submap variants from a frame cache (caveat-closure protocol).

Design: docs/design/p5_snail_prototype.md (ADR 0010). Reads oracle poses from the cache, only to
stack scans into each keyframe's LOCAL frame. Writes, per variant and session:
  submaps.npz       voxels: mean xyz, max z, kept-point count, sum raw strength, mean norm strength
  keyframes_gt.npz  global xy + heading at keyframes (evaluation only)

Modes:
  window  keyframe every `spacing` m; frames within +-half_window m of path (main protocol)
  causal  Hilger et al. 2025: keyframe every 3 m; robocentric grid of past points within
          `radius` m, 1 m voxels, at most 20 points per voxel. Our reading of the paper's
          rolling grid: points from the last `lookback` m of path that are within `radius` of the
          keyframe; per voxel the 20 MOST RECENT points are kept (paper does not say which 20).

usage: python -I .../build_variants.py --repo . --cache outputs/p5_snail/cache/snail_R_oculii.npz \
         --name main --mode window --spacing 10 --half-window 25 --crop 50 --voxel 0.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def keyframe_indices(path: np.ndarray, spacing: float) -> np.ndarray:
    marks = np.arange(0.0, path[-1] + 1e-9, spacing)
    return np.unique(np.searchsorted(path, marks))


def reduce_voxels(local, raw, norm, order, vox, cap):
    """Per occupied voxel: mean xyz, max z, count, sum raw, mean norm. If cap: keep only the
    `cap` points with the largest `order` (most recent) per voxel before reducing."""
    k = np.floor(local / vox).astype(np.int64)
    _, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.ravel()
    if cap is not None:
        srt = np.lexsort((-order, inv))
        g = inv[srt]
        start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
        rank = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))
        keep = srt[rank < cap]
        local, raw, norm, inv = local[keep], raw[keep], norm[keep], inv[keep]
        _, inv = np.unique(inv, return_inverse=True)
    n = np.bincount(inv)
    mean = np.stack([np.bincount(inv, weights=local[:, i]) / n for i in range(3)], 1)
    zmax = np.full(len(n), -np.inf)
    np.maximum.at(zmax, inv, local[:, 2])
    return (
        mean.astype(np.float32),
        zmax.astype(np.float32),
        n.astype(np.int32),
        np.bincount(inv, weights=raw).astype(np.float32),
        (np.bincount(inv, weights=norm) / n).astype(np.float32),
    )


def build(
    cache: Path,
    mode: str,
    spacing: float,
    half_window: float,
    crop: float,
    vox: float,
    cap: int | None,
    lookback: float,
    min_z: float = -np.inf,
    min_az: float = 0.0,
):
    z = np.load(cache, allow_pickle=False)
    pts, off, R, p = z["pts"], z["offsets"], z["R"], z["p"]
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    kf = keyframe_indices(path, spacing)
    out = dict(xyz=[], zmax=[], count=[], raw_sum=[], norm_mean=[], offsets=[0])
    for k in kf:
        if mode == "window":
            sel = np.flatnonzero(np.abs(path - path[k]) <= half_window)
        else:
            sel = np.flatnonzero(
                (path <= path[k]) & (path >= path[k] - lookback) & (np.arange(len(path)) <= k)
            )
        chunks, raw, norm, order = [], [], [], []
        for j in sel:
            q = pts[off[j] : off[j + 1]]
            q = q[q[:, 2] >= min_z]  # F7 floor gate (sensor frame); -inf = off
            if min_az > 0:  # F16 aspect gate: side-looking returns only (sensor frame, degrees)
                q = q[np.abs(np.degrees(np.arctan2(q[:, 1], q[:, 0]))) >= min_az]
            chunks.append(((q[:, :3].astype(np.float64) @ R[j].T + p[j]) - p[k]) @ R[k])
            raw.append(q[:, 3])
            norm.append(q[:, 4])
            order.append(np.full(len(q), j))
        loc = np.concatenate(chunks)
        raw, norm, order = np.concatenate(raw), np.concatenate(norm), np.concatenate(order)
        keep = (np.hypot(loc[:, 0], loc[:, 1]) <= crop) & np.isfinite(norm)
        m, zm, n, rs, nm = reduce_voxels(loc[keep], raw[keep], norm[keep], order[keep], vox, cap)
        for key, val in zip(("xyz", "zmax", "count", "raw_sum", "norm_mean"), (m, zm, n, rs, nm)):
            out[key].append(val)
        out["offsets"].append(out["offsets"][-1] + len(m))
    sub = {
        k: (np.concatenate(v) if k != "offsets" else np.array(v, np.int64)) for k, v in out.items()
    }
    gt = dict(xy=z["gt_xy"][kf], yaw=z["gt_heading"][kf], path=path[kf])
    odom = dict(xy=p[kf, :2], yaw=np.arctan2(R[kf, 1, 0], R[kf, 0, 0]))
    return (
        sub,
        gt,
        odom,
        dict(
            keyframes=len(kf),
            path_m=float(path[-1]),
            voxels_per_submap_median=float(np.median(np.diff(sub["offsets"]))),
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=("window", "causal"), required=True)
    ap.add_argument("--spacing", type=float, required=True)
    ap.add_argument("--half-window", type=float, default=25.0)
    ap.add_argument("--crop", type=float, required=True)
    ap.add_argument("--voxel", type=float, required=True)
    ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--lookback", type=float, default=150.0)
    ap.add_argument("--min-z", type=float, default=-np.inf, help="F7: drop sensor-frame z below")
    ap.add_argument("--min-azimuth", type=float, default=0.0, help="F16: keep |azimuth| >= deg")
    a = ap.parse_args()
    repo = a.repo.resolve()
    cache = a.cache if a.cache.is_absolute() else repo / a.cache
    sub, gt, odom, rep = build(
        cache, a.mode, a.spacing, a.half_window, a.crop, a.voxel, a.cap, a.lookback, a.min_z,
        a.min_azimuth,
    )
    d = repo / "outputs/p5_snail/variants" / a.name / cache.stem
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "submaps.npz", **sub)
    np.savez(d / "keyframes_gt.npz", **gt)
    np.savez(
        d / "keyframes_odom.npz", **odom
    )  # poses from the cache itself (real odometry for _ro caches)
    rep.update(vars(a) | dict(repo=str(repo), cache=str(cache)))
    (d / "build_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(
        json.dumps(
            {k: rep[k] for k in ("name", "keyframes", "path_m", "voxels_per_submap_median")}
            | {"session": cache.stem}
        )
    )


if __name__ == "__main__":
    main()
