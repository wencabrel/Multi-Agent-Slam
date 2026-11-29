"""Phase 5 step 5.3 on real data: persistent clusters + cycle-pair mining on NTU sessions.

Uses RIO-path odometry from the prototype cache (outputs/p5_snail/cache/ntu_<traj>_oculii_ro.npz,
ADR 0011 D7) and keyframes every 10 m (D3).  Per anchor keyframe: K = 5 slot windows of dense
accumulated static points (each slot capped at 4000 points so HDBSCAN stays bounded), clustered by
core.clusters.persistent; then core.descriptors.cycle_mining.mine_cycle_pairs.  No reference trajectory
is read.  Prints pair counts per delta (30/50/100/200 m).

usage: PYTHONPATH=. python experiments/phase5/cycle_mining_run.py loop3 [loop2 loop1]
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np

from core.clusters.persistent import K, persistent_clusters
from core.descriptors.cycle_mining import DELTAS_DEFAULT, mine_cycle_pairs

SPACING_M = 10.0
CACHE = Path("outputs/p5_snail/cache")


def keyframes(p, spacing=SPACING_M):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    idx, nxt = [0], spacing
    for i in range(1, len(d)):
        if d[i] >= nxt:
            idx.append(i); nxt = (np.floor(d[i] / spacing) + 1) * spacing
    return np.asarray(idx)


SLOT_CAP = 4000  # per slot, radar scenes have high density; HDBSCAN scales poorly past this


def pts_per_kf_slot(pts, off, R, p, kfs, i, n_frames, cap=SLOT_CAP):
    """List of K point sets (one per slot kfs[i+k] .. kfs[i+k+1]-1), each in kfs[i+k]'s frame,
    subsampled to cap points per slot so HDBSCAN finishes in bounded time."""
    out = []
    for k in range(K):
        a = int(kfs[i + k])
        b = int(kfs[i + k + 1]) if i + k + 1 < len(kfs) else n_frames
        acc = []
        for f in range(a, b):
            q = pts[off[f]:off[f + 1], :3].astype(np.float64)
            if not len(q): continue
            Ta = np.eye(4); Ta[:3, :3] = R[a]; Ta[:3, 3] = p[a]
            Tf = np.eye(4); Tf[:3, :3] = R[f]; Tf[:3, 3] = p[f]
            M = np.linalg.inv(Ta) @ Tf
            acc.append(q @ M[:3, :3].T + M[:3, 3])
        q_all = np.concatenate(acc) if acc else np.zeros((0, 3))
        if len(q_all) > cap:
            sel = np.random.default_rng(i * 10 + k).choice(len(q_all), cap, replace=False)
            q_all = q_all[sel]
        out.append(np.concatenate([q_all, np.zeros((len(q_all), 2))], axis=1))
    return out


def kf_poses(R, p, kfs, i):
    """K poses mapping slot-local frames into anchor kfs[i]'s frame."""
    Ta_inv = np.eye(4); Ta_inv[:3, :3] = R[int(kfs[i])].T
    Ta_inv[:3, 3] = -R[int(kfs[i])].T @ p[int(kfs[i])]
    out = []
    for k in range(K):
        kk = int(kfs[i + k]) if i + k < len(kfs) else int(kfs[-1])
        Tk = np.eye(4); Tk[:3, :3] = R[kk]; Tk[:3, 3] = p[kk]
        out.append(Ta_inv @ Tk)
    return out


def main():
    for traj in sys.argv[1:]:
        z = np.load(CACHE / f"ntu_{traj}_oculii_ro.npz")
        pts, off, R, p = z["pts"], z["offsets"], z["R"], z["p"]
        n_frames = len(off) - 1
        kfs = keyframes(p)
        n_kf = max(0, len(kfs) - K + 1)
        poses, clusters_by_kf = [], []
        t0 = time.time()
        for i in range(n_kf):
            T = np.eye(4); T[:3, :3] = R[int(kfs[i])]; T[:3, 3] = p[int(kfs[i])]
            poses.append(T)
            slot_pts = pts_per_kf_slot(pts, off, R, p, kfs, i, n_frames)
            slot_poses = kf_poses(R, p, kfs, i)
            try:
                cl = persistent_clusters(slot_pts, slot_poses)
            except ValueError:
                cl = []
            clusters_by_kf.append(cl)
            if i % 25 == 0 or i == n_kf - 1:
                print(f"[{traj}] kf {i+1}/{n_kf}  clusters={len(cl)}  elapsed={time.time()-t0:.0f}s", flush=True)
        poses = np.stack(poses) if poses else np.zeros((0, 4, 4))
        t_prep = time.time() - t0
        t_mine = time.time()
        pairs = mine_cycle_pairs(clusters_by_kf, poses, deltas=DELTAS_DEFAULT)
        t_mine = time.time() - t_mine
        per_delta = {d: 0 for d in DELTAS_DEFAULT}
        for cp in pairs: per_delta[cp.delta] += 1
        print(json.dumps({
            "traj": traj, "frames": n_frames, "keyframes": len(kfs), "anchor_keyframes": n_kf,
            "mean_clusters_per_kf": round(float(np.mean([len(c) for c in clusters_by_kf])), 2),
            "t_prep_s": round(t_prep, 1), "t_mine_s": round(t_mine, 2),
            "pairs_per_delta": per_delta, "total_pairs": len(pairs),
        }, indent=1), flush=True)


if __name__ == "__main__":
    main()
