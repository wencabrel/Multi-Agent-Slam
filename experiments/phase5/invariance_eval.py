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

Dense mode (--dense, ADR 0011 D8, fixed after the single-frame BLOCKER and before its own run): a
keyframe's points are all frames up to the next keyframe; no azimuth gate; same thresholds. Both
modes also report a viewpoint-shift curve (diagnostic, not the verdict).

usage: PYTHONPATH=. python experiments/phase5/invariance_eval.py --repo . --traj loop3 [--dense]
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


def keyframe_points(pts, off, T_odom, kfs, i: int, dense: bool) -> np.ndarray:
    """Points of keyframe kfs[i] in its own frame. Single-frame: that frame only. Dense (ADR 0011
    D8): every frame from kfs[i] up to the frame before kfs[i + 1] (last keyframe: up to the last
    frame), carried into kfs[i]'s frame by odometry."""
    k = int(kfs[i])
    if not dense:
        return pts[off[k] : off[k + 1]].astype(np.float64)
    end = int(kfs[i + 1]) if i + 1 < len(kfs) else len(off) - 1
    Tk_inv, acc = np.linalg.inv(T_odom[k]), []
    for f in range(k, end):
        p = pts[off[f] : off[f + 1]].astype(np.float64)
        M = Tk_inv @ T_odom[f]
        q = p.copy()
        q[:, :3] = p[:, :3] @ M[:3, :3].T + M[:3, 3]
        acc.append(q)
    return np.concatenate(acc) if acc else np.zeros((0, 5))


def window_clusters(pts, off, T_odom, kfs, gate: bool, dense: bool = False):
    """-> per window (A/B label later): list of (centroid_ref [3], member xyz in ref frame) and the
    number of clusters; reference = the window's first keyframe, poses from odometry only."""
    out = []
    for w in range(len(kfs) // K):
        ks = kfs[w * K : (w + 1) * K]
        frames = []
        for i in range(w * K, (w + 1) * K):
            p = keyframe_points(pts, off, T_odom, kfs, i, dense)
            if gate:
                p = p[np.abs(np.degrees(np.arctan2(p[:, 1], p[:, 0]))) >= MIN_AZ_DEG]
            frames.append(p)
        Tref_inv = np.linalg.inv(T_odom[ks[0]])
        poses = [Tref_inv @ T_odom[k] for k in ks]
        xyz = np.concatenate([f[:, :3] @ T[:3, :3].T + T[:3, 3] for f, T in zip(frames, poses)])
        cl = persistent_clusters(frames, poses)
        out.append((ks[0], [(c.centroid, xyz[c.members], c.persistence) for c in cl]))
    return out


def _to_world(W, T_ref, E):
    """Window clusters -> per window (centroids XY [n, 2], cell keys, sizes in cells), reference
    frame (scoring only)."""
    out = []
    for k0, cl in W:
        if not np.isfinite(T_ref[k0]).all():
            out.append((np.zeros((0, 2)), [], []))
            continue
        M = T_ref[k0] @ E
        cen = np.array([(M[:3, :3] @ c + M[:3, 3])[:2] for c, _, _ in cl]).reshape(-1, 2)
        keys = [cells(m @ M[:3, :3].T[:, :2] + M[:2, 3]) for _, m, _ in cl]
        out.append((cen, keys, [len(k) for k in keys]))
    return out


def shift_curve(pts, off, T_odom, kfs, T_ref, E, dense, shifts=(9, 18, 45)) -> dict:
    """Diagnostic (not the verdict): the same windows rebuilt from keyframes shifted along the path;
    median IoU against the unshifted windows, matched window by window."""
    base = _to_world(window_clusters(pts, off, T_odom, kfs, False, dense), T_ref, E)
    step = float(np.median(np.linalg.norm(np.diff(np.asarray(T_odom)[:, :2, 3], axis=0), axis=1)))
    out = {}
    for sh in shifts:
        k2 = np.clip(kfs + sh, 0, len(off) - 2)
        o = _to_world(window_clusters(pts, off, T_odom, k2, False, dense), T_ref, E)
        r = [match_iou(a[0], b[0], a[1], b[1]) for a, b in zip(base, o) if len(a[0]) and len(b[0])]
        r = np.concatenate(r) if r else np.zeros(0)
        m = np.isfinite(r)
        out[f"{sh}_frames_{sh * step:.1f}m"] = dict(
            match_fraction=float(m.mean()) if len(m) else float("nan"),
            median_iou=float(np.median(r[m])) if m.any() else float("nan"),
        )
    return out


def evaluate(repo: Path, traj: str, dense: bool = False) -> dict:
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
        np.sum(np.linalg.norm(np.diff(z["p"][:, :2], axis=0), axis=1))), dense=dense, variants={})
    for gate in ((False,) if dense else (False, True)):  # D8: no gate in the dense run
        W = window_clusters(pts, off, T_odom, kfs, gate, dense)
        for ext_name, E in (("radar_to_livox", _livox_extrinsic(repo)), ("identity", np.eye(4))):
            Ww = _to_world(W, T_ref, E)
            n_cl = [len(cl) for _, cl in W]
            sizes = np.concatenate([np.asarray(s, float) for _, _, s in Ww] + [np.zeros(0)])
            ca = np.concatenate([Ww[w][0] for w in range(0, len(Ww), 2)] + [np.zeros((0, 2))])  # A = even
            cb = np.concatenate([Ww[w][0] for w in range(1, len(Ww), 2)] + [np.zeros((0, 2))])  # B = odd
            ka = [k for w in range(0, len(Ww), 2) for k in Ww[w][1]]
            kb = [k for w in range(1, len(Ww), 2) for k in Ww[w][1]]
            r = match_iou(ca, cb, ka, kb)
            m = np.isfinite(r)
            med = float(np.median(r[m])) if m.any() else float("nan")
            res["variants"][f"gate{int(gate)}_{ext_name}"] = dict(
                azimuth_gate=gate, extrinsic=ext_name,
                clusters_per_window_median=float(np.median(n_cl)), windows_with_no_cluster=int(np.sum(np.array(n_cl) == 0)),
                cluster_cells_median_q90=[float(np.median(sizes)), float(np.percentile(sizes, 90))] if len(sizes) else None,
                A_clusters=int(len(ca)), B_clusters=int(len(cb)), matched=int(m.sum()),
                match_fraction=float(m.mean()) if len(m) else float("nan"),
                median_iou_matched=med, iou_q25_q75=[float(x) for x in np.percentile(r[m], [25, 75])] if m.any() else None,
                mean_iou_unmatched_as_zero=float(np.nan_to_num(r).mean()) if len(r) else float("nan"),
                verdict="PASS" if med >= PASS_IOU else "BLOCKER" if med < BLOCK_IOU else "BETWEEN",
            )
    res["shift_curve_diagnostic"] = shift_curve(pts, off, T_odom, kfs, T_ref, _livox_extrinsic(repo), dense)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--traj", default="loop3")
    ap.add_argument("--dense", action="store_true", help="ADR 0011 D8: accumulate all frames per keyframe")
    a = ap.parse_args()
    res = evaluate(a.repo.resolve(), a.traj, a.dense)
    out = a.repo.resolve() / "outputs/phase5" / f"invariance_{a.traj}{'_dense' if a.dense else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
