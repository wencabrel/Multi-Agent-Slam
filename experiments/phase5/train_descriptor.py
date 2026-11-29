"""Phase 5 step 5.4: triplet training of the cluster descriptor head and the NetVLAD pool.

Design: docs/design/cluster_descriptor.md; recipe fixed in ADR 0016.  No reference-pose supervision:
positives come from core.descriptors.cycle_mining (step 5.3).

Pipeline:
  1. Load the frozen Phase 2 encoder from outputs/front_end/runs/ntu_icp_full/last.pt.
  2. Per keyframe (every 10 m along the RIO path) run the encoder once and cache per-cluster features
     F_c in R^256 and centroids (own-frame) on disk under scratchpad/features_<traj>.npz.
  3. Build a per-keyframe cluster list with .centroid for cycle_mining, mine (anchor, positive)
     cycle pairs at delta in {3, 5} keyframes, cache to scratchpad/pairs_<traj>.npz.
  4. Triplet training of the ClusterDescriptor head ONLY, on cluster triplets (R^128).  The NetVLADPool is
     instantiated and saved but receives no gradient here (the loss never calls it); it is trained in
     experiments/phase5/train_scan_descriptor.py.  Hard negatives re-mined each epoch.  Adam lr 1e-4,
     decay 0.95, batch 32, 30 epochs.
  5. After each epoch, val Recall@1 on loop2 self-pairs (band |i - j| > 1000 frames, R^128 cosine).
  6. Save outputs/phase5/descriptor/last.pt and per-epoch train.jsonl.

usage: PYTHONPATH=. python experiments/phase5/train_descriptor.py --repo . --name run1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from core.clusters.persistent import K as K_SLOT
from core.descriptors import ClusterDescriptor, MARGIN, NetVLADPool, triplet_loss
from core.descriptors.cycle_mining import DELTAS_DEFAULT, mine_cycle_pairs, add_hard_negatives, CyclePair
from core.pipeline.datasets.reference import read_gt_odom  # scoring only, used in the val Recall@1
from core.radar.cluster_encoder import ClusterAwareEncoder
from core.radar.preprocess import BatchedPreprocessedFrame

HERE = Path(__file__).resolve().parent
SP = Path("/tmp/claude-1000/-home-wen-Desktop-4D-Super/7846d72a-7dbf-46ec-934d-ec898ffa1d15/scratchpad")
SPACING_M = 10.0
TRAIN_TRAJ, VAL_TRAJ = ("loop1", "nyl", "garden"), "loop2"
DELTAS_TRAIN = (3, 5)
LR, LR_DECAY, BATCH, EPOCHS = 1e-4, 0.95, 32, 30
VAL_BAND = 80   # keyframes (~ 800 m path separation at 10 m spacing; matches ADR 0014's 1000-frame band)


# ---------------------------------------------------------------------------- data prep
def keyframes_from_rio(repo: Path, traj: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keyframes every 10 m on the RIO path.  Returns (frame indices, poses [N,4,4], timestamps)."""
    z = np.load(repo / f"outputs/front_end/rio/ntu_{traj}.npz")
    p, R, t = z["p"], z["R"], z["t"]
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    idx, nxt = [0], SPACING_M
    for i in range(1, len(d)):
        if d[i] >= nxt:
            idx.append(i); nxt = (np.floor(d[i] / SPACING_M) + 1) * SPACING_M
    kfs = np.asarray(idx)
    T = np.tile(np.eye(4), (len(kfs), 1, 1))
    T[:, :3, :3] = R[kfs]; T[:, :3, 3] = p[kfs]
    return kfs, T, t


@torch.no_grad()
def precompute_features(repo: Path, traj: str, enc: ClusterAwareEncoder, dev: str) -> dict:
    """Run the frozen encoder on each keyframe once; cache cluster features, centroids, masks."""
    cache_path = SP / f"features_{traj}.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}
    kfs, poses, t = keyframes_from_rio(repo, traj)
    # Load the preprocessed radar cache (same cache Phase 2 trained on).
    z = np.load(repo / f"outputs/front_end/cache/ntu_{traj}.npz")
    pts, cids, ndup = z["points"], z["cluster_ids"], z["is_dup"]
    n_clusters = z["n_clusters"]
    feats = []; cents = []; masks = []; L_max = int(n_clusters[kfs].max())
    for k in kfs:
        p = torch.from_numpy(pts[k:k + 1]).to(dev)
        c = torch.from_numpy(cids[k:k + 1].astype(np.int64)).to(dev)
        n = torch.from_numpy(n_clusters[k:k + 1].astype(np.int64)).to(dev)
        d = torch.from_numpy(ndup[k:k + 1]).to(dev)
        s = torch.arange(p.shape[1], device=dev).unsqueeze(0)
        src = BatchedPreprocessedFrame(points=p, cluster_ids=c, n_clusters=n, source_indices=s, is_duplicate=d)
        e = enc(src, src)
        f = e.cluster_feat_src[0].cpu().numpy()        # [L_max_this, 256]
        ce = e.cluster_cent_src[0].cpu().numpy()       # [L_max_this, 3]
        mk = e.cluster_mask_src[0].cpu().numpy()       # [L_max_this]
        pad = L_max - f.shape[0]
        if pad > 0:
            f = np.pad(f, ((0, pad), (0, 0))); ce = np.pad(ce, ((0, pad), (0, 0)))
            mk = np.pad(mk, (0, pad), constant_values=False)
        feats.append(f.astype(np.float32)); cents.append(ce.astype(np.float32)); masks.append(mk)
    out = dict(kfs=kfs, poses=poses.astype(np.float32), t=t,
               feats=np.stack(feats), cents=np.stack(cents), masks=np.stack(masks))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    return out


class _Cluster:
    def __init__(self, centroid: np.ndarray) -> None:
        self.centroid = centroid


def mine_pairs_for(data: dict) -> list[CyclePair]:
    kfs = data["kfs"]
    clusters_by_kf = []
    for i in range(len(kfs)):
        m = data["masks"][i].astype(bool)
        clusters_by_kf.append([_Cluster(data["cents"][i, j]) for j in range(len(m)) if m[j]])
    return mine_cycle_pairs(clusters_by_kf, data["poses"], deltas=DELTAS_TRAIN)


# ---------------------------------------------------------------------------- val Recall@1
def val_recall(data: dict, head: ClusterDescriptor | None, dev: str, band: int = VAL_BAND, n_query: int = 1000) -> float:
    """Masked-mean scan descriptor, exclude |i-j| <= band.  GT scores only.
    head=None gives the ADR 0014 baseline (R^256 masked-mean of raw encoder features);
    otherwise the head (R^128) descriptor.  Both are L2-normalised before cosine."""
    feats = torch.from_numpy(data["feats"]).to(dev)              # [N_kf, L_max, 256]
    masks = torch.from_numpy(data["masks"]).to(dev)              # [N_kf, L_max]
    with torch.no_grad():
        src = feats if head is None else head(feats)              # [N_kf, L_max, D]
        m = masks.unsqueeze(-1).to(src.dtype)
        scan = (src * m).sum(1) / m.sum(1).clamp_min(1.0)
        scan = scan / scan.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # GT positions for scoring only
    g = read_gt_odom(Path(".").resolve() / f"data/ntu4dradlm/{VAL_TRAJ}/gt_odom.txt")
    # Load the RIO cache to get keyframe timestamps
    zr = np.load(Path(".").resolve() / f"outputs/front_end/rio/ntu_{VAL_TRAJ}.npz")
    import importlib.util as _iu
    _s = _iu.spec_from_file_location("te", Path("experiments/front_end/traj_eval.py"))
    te = _iu.module_from_spec(_s); _s.loader.exec_module(te)
    P = te.interp_gt(g.t, g.xyz, g.quat_xyzw, zr["t"])
    kfs = data["kfs"]
    kf_xy = P[kfs, :2, 3]
    ok = np.isfinite(kf_xy).all(-1)
    good = np.flatnonzero(ok)
    good = good[np.linspace(0, len(good) - 1, min(n_query, len(good))).astype(int)]
    feat_np = scan.cpu().numpy()
    idx_all = np.arange(len(kfs))
    hits = used = 0
    for q in good:
        dmask = (np.abs(idx_all - q) > band) & ok
        if not dmask.any(): continue
        sims = feat_np[dmask] @ feat_np[q]
        nn = np.flatnonzero(dmask)[sims.argmax()]
        d_all = np.linalg.norm(kf_xy[dmask] - kf_xy[q], axis=1)
        if d_all.min() <= 10.0:
            used += 1
            hits += np.linalg.norm(kf_xy[nn] - kf_xy[q]) <= 10.0
    return hits / used if used else 0.0


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--name", default="run1")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    a = ap.parse_args()
    repo = a.repo.resolve()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    enc = ClusterAwareEncoder().to(dev).eval()
    sd = torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)
    enc.load_state_dict(sd["enc"])
    for p in enc.parameters(): p.requires_grad_(False)

    # 1. Precompute features for train trajectories + val.
    data = {}
    for tr in list(TRAIN_TRAJ) + [VAL_TRAJ]:
        t0 = time.time()
        data[tr] = precompute_features(repo, tr, enc, dev)
        print(json.dumps({"precompute": tr, "n_kf": int(len(data[tr]["kfs"])), "s": round(time.time() - t0)}), flush=True)

    # 2. Mine positive pairs per train trajectory (one-time, geometric).
    pairs_by_traj = {}
    for tr in TRAIN_TRAJ:
        pairs = mine_pairs_for(data[tr])
        pairs_by_traj[tr] = pairs
        print(json.dumps({"mine": tr, "pairs": len(pairs)}), flush=True)
    total_pairs = sum(len(v) for v in pairs_by_traj.values())
    print(json.dumps({"total_train_pairs": total_pairs}), flush=True)

    # 3. Models + optimiser.
    head = ClusterDescriptor().to(dev)
    pool = NetVLADPool().to(dev)
    opt = torch.optim.Adam(list(head.parameters()) + list(pool.parameters()), lr=LR)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, LR_DECAY)

    # Baseline val Recall@1: frozen encoder features alone, no head (ADR 0014).
    r0 = val_recall(data[VAL_TRAJ], None, dev)
    print(json.dumps({"baseline_val_recall": round(float(r0), 3)}), flush=True)

    out_dir = repo / "outputs/phase5/descriptor" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "train.jsonl", "a")
    log.write(json.dumps({"start": a.name, "baseline_val_recall": round(float(r0), 3)}) + "\n"); log.flush()

    rng = np.random.default_rng(0)
    losses_history = []
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        head.train(); pool.train()
        # Per-epoch hard-negative mining per trajectory: build the current descriptor table per kf.
        epoch_triplets = []
        for tr, pairs in pairs_by_traj.items():
            if not pairs: continue
            feats = torch.from_numpy(data[tr]["feats"]).to(dev)
            masks = torch.from_numpy(data[tr]["masks"]).to(dev)
            with torch.no_grad():
                d128 = head(feats).cpu().numpy()                    # [N_kf, L_max, 128]
            mks = masks.cpu().numpy()
            def desc_fn(kf: int, j: int):
                return d128[kf, j]
            # add_hard_negatives needs pair.cluster_centroids_world_by_kf to pick neg_far; already set by mine_cycle_pairs
            ts = add_hard_negatives(pairs, desc_fn, far_m=50.0)
            for m in range(len(ts.anchor)):
                akf, aj = int(ts.anchor_kf[m]), int(ts.anchor[m])
                pkf, pj = int(ts.positive_kf[m]), int(ts.positive[m])
                # Pick neg from same-frame OR far, uniformly if both exist
                opts = [n for n in (ts.neg_same_frame[m], ts.neg_far[m]) if n >= 0]
                if not opts: continue
                nj = int(rng.choice(opts))
                epoch_triplets.append((tr, akf, aj, pkf, pj, akf, nj))
        rng.shuffle(epoch_triplets)
        if not epoch_triplets:
            print(json.dumps({"epoch": epoch, "err": "no triplets"})); break
        losses = []
        for b0 in range(0, len(epoch_triplets), a.batch):
            batch = epoch_triplets[b0:b0 + a.batch]
            a_vec, p_vec, n_vec = [], [], []
            for tr, akf, aj, pkf, pj, nkf, nj in batch:
                F = torch.from_numpy(data[tr]["feats"]).to(dev)
                a_vec.append(F[akf, aj])
                p_vec.append(F[pkf, pj])
                n_vec.append(F[nkf, nj])
            a_t = head(torch.stack(a_vec).unsqueeze(1)).squeeze(1)
            p_t = head(torch.stack(p_vec).unsqueeze(1)).squeeze(1)
            n_t = head(torch.stack(n_vec).unsqueeze(1)).squeeze(1)
            loss = triplet_loss(a_t, p_t, n_t)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(float(loss))
        sch.step()
        head.eval(); pool.eval()
        rv = val_recall(data[VAL_TRAJ], head, dev)
        mean_loss = float(np.mean(losses))
        losses_history.append(mean_loss)
        row = {"epoch": epoch, "s": round(time.time() - t0), "lr": sch.get_last_lr()[0],
               "triplets": len(epoch_triplets), "loss": round(mean_loss, 4),
               "val_recall": round(float(rv), 3)}
        print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()
        torch.save({"head": head.state_dict(), "pool": pool.state_dict(), "epoch": epoch,
                    "config": {"K": pool.n_clusters, "margin": MARGIN}}, out_dir / "last.pt")
        # Stop criteria (ADR 0016 D5): check at epoch 3.
        if epoch == 3:
            if not (losses_history[0] > losses_history[1] > losses_history[2]):
                print(json.dumps({"stop": "loss not monotone", "losses": [round(l, 4) for l in losses_history]})); break
            if rv <= float(r0):
                print(json.dumps({"stop": "val recall did not beat baseline", "r0": round(float(r0), 3), "r3": round(float(rv), 3)})); break
    log.close()


if __name__ == "__main__":
    main()
