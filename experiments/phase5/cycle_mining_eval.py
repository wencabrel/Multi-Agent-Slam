"""Phase 5 step 5.3 check: are the mined (anchor, positive) cluster pairs the same physical cluster?

Evaluation only (reads the reference trajectory to score; the mining sees RIO odometry only; ADR 0011 D5).
Per mined pair: carry both cluster centroids into the reference frame with the keyframe's reference pose
(radar->livox extrinsic, as invariance_eval) and report the XY distance between them.  A static scene means
the same physical cluster sits at about the same reference position; viewpoint changes move a cluster
centroid by about 1-2 m, so < 2 m counts as the same cluster.  Chance baseline: the same statistic for the
anchor against a RANDOM cluster of the positive keyframe (so the table shows what matching adds).

usage: PYTHONPATH=. python experiments/phase5/cycle_mining_eval.py --repo . --traj loop3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from core.clusters.persistent import K, persistent_clusters
from core.descriptors.cycle_mining import DELTAS_DEFAULT, mine_cycle_pairs
from core.pipeline.datasets.reference import read_gt_odom

HERE = Path(__file__).resolve().parent


def _load(name: str):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


run, inv = _load("cycle_mining_run"), _load("invariance_eval")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--traj", required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    z = np.load(repo / f"outputs/p5_snail/cache/ntu_{a.traj}_oculii_ro.npz")
    pts, off, R, p, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
    n_frames = len(off) - 1
    kfs = run.keyframes(p)
    n_kf = max(0, len(kfs) - K + 1)
    poses, clusters = [], []
    t0 = time.time()
    for i in range(n_kf):
        poses.append(inv._se3(R[int(kfs[i])], p[int(kfs[i])]))
        try:
            clusters.append(persistent_clusters(run.pts_per_kf_slot(pts, off, R, p, kfs, i, n_frames), run.kf_poses(R, p, kfs, i)))
        except ValueError:
            clusters.append([])
    poses = np.stack(poses)
    pairs = mine_cycle_pairs(clusters, poses, deltas=DELTAS_DEFAULT)

    # --- scoring (reference frame; scoring only)
    te_spec = importlib.util.spec_from_file_location("traj_eval", repo / "experiments/front_end/traj_eval.py")
    te = importlib.util.module_from_spec(te_spec)
    te_spec.loader.exec_module(te)
    g = read_gt_odom(repo / f"data/ntu4dradlm/{a.traj}/gt_odom.txt")
    T_ref = te.interp_gt(g.t, g.xyz, g.quat_xyzw, t)
    E = inv._livox_extrinsic(repo)

    def world(kf: int, c: np.ndarray) -> np.ndarray | None:
        T = T_ref[int(kfs[kf])]
        if not np.isfinite(T).all():
            return None
        M = T @ E
        return (M[:3, :3] @ c + M[:3, 3])[:2]

    rng = np.random.default_rng(0)
    res = {}
    for d in DELTAS_DEFAULT:
        dist, chance = [], []
        for cp in pairs:
            if cp.delta != d:
                continue
            ca = clusters[cp.anchor_kf][cp.anchor].centroid
            cb = clusters[cp.positive_kf][cp.positive].centroid
            wa, wb = world(cp.anchor_kf, ca), world(cp.positive_kf, cb)
            if wa is None or wb is None:
                continue
            dist.append(np.linalg.norm(wa - wb))
            j = int(rng.integers(len(clusters[cp.positive_kf])))
            wr = world(cp.positive_kf, clusters[cp.positive_kf][j].centroid)
            if wr is not None:
                chance.append(np.linalg.norm(wa - wr))
        dist, chance = np.array(dist), np.array(chance)
        res[f"delta_{d}"] = dict(
            pairs=int(len(dist)),
            ref_dist_median_m=round(float(np.median(dist)), 2) if len(dist) else None,
            ref_dist_p90_m=round(float(np.percentile(dist, 90)), 2) if len(dist) else None,
            frac_lt_2m=round(float((dist < 2).mean()), 3) if len(dist) else None,
            frac_lt_5m=round(float((dist < 5).mean()), 3) if len(dist) else None,
            chance_frac_lt_2m=round(float((chance < 2).mean()), 3) if len(chance) else None,
        )
    allp = [r for r in res.values() if r["pairs"]]
    print(json.dumps(dict(traj=a.traj, anchor_keyframes=n_kf, pairs=len(pairs), seconds=round(time.time() - t0), by_delta=res), indent=1))


if __name__ == "__main__":
    main()
