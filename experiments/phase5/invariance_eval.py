"""Phase 5 step 5.1 check: viewpoint invariance of persistent clusters (GUIDELINE Phase 5 hard
blocker: median IoU >= 0.6 passes, < 0.5 blocks).

Evaluation only. It reads the reference trajectory (NTU gt_odom) to score; the clustering itself
sees only RIO odometry and radar points (core/clusters/persistent.py). It lives in experiments/,
not core/clusters/, so the zero-reference grep on core/ stays strict (ADR 0011 D5).

Protocol, fixed before the first run (ADR 0011 D3, D7; docs/design/persistent_clusters.md):
  - held-out trajectory: NTU loop3 (Phase 2 test split; gt_odom reliable per ADR 0007)
  - keyframes every 10 m of RIO path; points of a keyframe = that frame's Doppler-static points
    (prototype cache outputs/p5_snail/cache/ntu_<traj>_oculii_ro.npz, RIO poses, no reference)
  - non-overlapping windows of K = 5 keyframes; set A = even windows, B = odd windows, so the two
    sets share no frame and see shared structure from different positions
  - window clusters mapped to the reference world frame through the window's first keyframe
  - each A cluster matched to the nearest B cluster centroid within 2 m (XY); IoU of the 1 m XY
    cells occupied by the two clusters' points
  - variants: all static points / |azimuth| >= 30 deg; radar->body extrinsic radar->livox (primary;
    the gt_odom body frame is undocumented) and identity (sensitivity check)

usage: PYTHONPATH=. python experiments/phase5/invariance_eval.py --repo . --traj loop3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.clusters.persistent import K, persistent_clusters
from core.pipeline.datasets.reference import read_gt_odom

HERE = Path(__file__).resolve().parent
SPACING_M, MATCH_R_M, CELL_M, MIN_AZ_DEG = 10.0, 2.0, 1.0, 30.0
PASS_IOU, BLOCK_IOU = 0.6, 0.5


def keyframes(p: np.ndarray, spacing: float = SPACING_M) -> np.ndarray:
    """Frame indices where cumulative XY path length first reaches each multiple of spacing."""
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    idx, nxt = [0], spacing
    for i in range(1, len(d)):
        if d[i] >= nxt:
            idx.append(i)
            nxt = (np.floor(d[i] / spacing) + 1) * spacing
    return np.asarray(idx)


def cells(xy: np.ndarray, cell: float = CELL_M) -> np.ndarray:
    """Sorted unique int64 keys of the occupied cells."""
    ij = np.floor(xy / cell).astype(np.int64)
    return np.unique(ij[:, 0] * 2_000_003 + ij[:, 1])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = len(np.intersect1d(a, b, assume_unique=True))
    return inter / (len(a) + len(b) - inter)


def match_iou(ca, cb, ka, kb, r: float = MATCH_R_M) -> np.ndarray:
    """ca [Na, 2], cb [Nb, 2] centroids; ka, kb lists of cell keys. -> IoU per A cluster, NaN where
    no B centroid lies within r."""
    out = np.full(len(ca), np.nan)
    if len(cb) == 0:
        return out
    for i, c in enumerate(ca):
        d = np.linalg.norm(cb - c, axis=1)
        j = int(d.argmin())
        if d[j] <= r:
            out[i] = iou(ka[i], kb[j])
    return out


def _se3(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _livox_extrinsic(repo: Path) -> np.ndarray:
    lines = (repo / "data/ntu4dradlm/calib/calib_radar_to_livox.txt").read_text().splitlines()
    v = {ln.split(":")[0].strip(): [float(x) for x in ln.split(":")[1].split()] for ln in lines if ":" in ln and not ln.startswith("#")}
    return _se3(np.array(v["R"]).reshape(3, 3), np.array(v["T"]))


def window_clusters(pts, off, T_odom, kfs, gate: bool):
    """-> per window (A/B label later): list of (centroid_ref [3], member xyz in ref frame) and the
    number of clusters; reference = the window's first keyframe, poses from odometry only."""
    out = []
    for w in range(len(kfs) // K):
        ks = kfs[w * K : (w + 1) * K]
        frames = []
        for k in ks:
            p = pts[off[k] : off[k + 1]].astype(np.float64)
            if gate:
                p = p[np.abs(np.degrees(np.arctan2(p[:, 1], p[:, 0]))) >= MIN_AZ_DEG]
            frames.append(p)
        Tref_inv = np.linalg.inv(T_odom[ks[0]])
        poses = [Tref_inv @ T_odom[k] for k in ks]
        xyz = np.concatenate([f[:, :3] @ T[:3, :3].T + T[:3, 3] for f, T in zip(frames, poses)])
        cl = persistent_clusters(frames, poses)
        out.append((ks[0], [(c.centroid, xyz[c.members], c.persistence) for c in cl]))
    return out


def evaluate(repo: Path, traj: str) -> dict:
    s = importlib.util.spec_from_file_location("traj_eval", repo / "experiments/front_end/traj_eval.py")
    te = importlib.util.module_from_spec(s)
    s.loader.exec_module(te)
    z = np.load(repo / f"outputs/p5_snail/cache/ntu_{traj}_oculii_ro.npz")
    pts, off, t = z["pts"], z["offsets"], z["t"]
    T_odom = np.stack([_se3(R, p) for R, p in zip(z["R"], z["p"])])
    kfs = keyframes(z["p"])
    g = read_gt_odom(repo / f"data/ntu4dradlm/{traj}/gt_odom.txt")  # scoring only
    T_ref = te.interp_gt(g.t, g.xyz, g.quat_xyzw, t)
    res = dict(traj=traj, frames=len(t), keyframes=len(kfs), windows=len(kfs) // K, path_m=float(
        np.sum(np.linalg.norm(np.diff(z["p"][:, :2], axis=0), axis=1))), variants={})
    for gate in (False, True):
        W = window_clusters(pts, off, T_odom, kfs, gate)
        for ext_name, E in (("radar_to_livox", _livox_extrinsic(repo)), ("identity", np.eye(4))):
            sets = {0: ([], []), 1: ([], [])}  # A = even windows, B = odd windows
            n_cl = []
            for w, (k0, cl) in enumerate(W):
                n_cl.append(len(cl))
                if not np.isfinite(T_ref[k0]).all():
                    continue
                M = T_ref[k0] @ E
                for cen, mem, _ in cl:
                    sets[w % 2][0].append((M[:3, :3] @ cen + M[:3, 3])[:2])
                    sets[w % 2][1].append(cells(mem @ M[:3, :3].T[:, :2] + M[:2, 3]))
            ca, cb = np.array(sets[0][0]).reshape(-1, 2), np.array(sets[1][0]).reshape(-1, 2)
            r = match_iou(ca, cb, sets[0][1], sets[1][1])
            m = np.isfinite(r)
            med = float(np.median(r[m])) if m.any() else float("nan")
            res["variants"][f"gate{int(gate)}_{ext_name}"] = dict(
                azimuth_gate=gate, extrinsic=ext_name,
                clusters_per_window_median=float(np.median(n_cl)), windows_with_no_cluster=int(np.sum(np.array(n_cl) == 0)),
                A_clusters=int(len(ca)), B_clusters=int(len(cb)), matched=int(m.sum()),
                match_fraction=float(m.mean()) if len(m) else float("nan"),
                median_iou_matched=med, iou_q25_q75=[float(x) for x in np.percentile(r[m], [25, 75])] if m.any() else None,
                mean_iou_unmatched_as_zero=float(np.nan_to_num(r).mean()) if len(r) else float("nan"),
                verdict="PASS" if med >= PASS_IOU else "BLOCKER" if med < BLOCK_IOU else "BETWEEN",
            )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--traj", default="loop3")
    a = ap.parse_args()
    res = evaluate(a.repo.resolve(), a.traj)
    out = a.repo.resolve() / "outputs/phase5" / f"invariance_{a.traj}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
