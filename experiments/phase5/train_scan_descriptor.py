"""Phase 5 step 5.4 (corrected): scan-level triplet training of the NetVLAD pool, with / without cluster position.

Why: the cluster-level trainer (train_descriptor.py) never trained the pool (the loss only used head outputs), and a
plain mean of cluster vectors has no layout, so the scan descriptor was a weak candidate generator (top-10 recall
0.45-0.55 on loop2<->loop3 against 0.90-1.00 for the handcrafted descriptors; more context made it worse).

Model (experimental, in experiments/ until proven): per cluster  x = [F_c (256), centroid/50 (3, optional)]
  -> LayerNorm -> Linear 256 -> ReLU -> Linear 128 -> L2   (PosHead)
  -> NetVLADPool (core, K=16, 2048 -> 512)  -> scan descriptor R^512.
Positives (no reference): keyframes within 35 m of the anchor along the odometry (1-3 keyframes either side);
negatives: keyframes more than 100 m from the anchor in the odometry frame, semi-hard mined per epoch
(closest negative that is still farther than the positive; fallback: hardest).  Margin 0.3, Adam 1e-4, decay 0.95.
Train: loop1, nyl, garden (RIO keyframes of the Phase 2 cache); val: loop2 self-retrieval (GT scores only).
After training, descriptors for the PROTOTYPE keyframes are written as distance matrices (describe_suite format).

usage: PYTHONPATH=. python experiments/phase5/train_scan_descriptor.py --repo . --out az30_rio_win150c100_lrnV
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from core.descriptors import MARGIN, NetVLADPool, triplet_loss
from core.radar.cluster_encoder import ClusterAwareEncoder

HERE = Path(__file__).resolve().parent
TRAIN, VAL = ("loop1", "nyl", "garden"), "loop2"
LR, DECAY, BATCH, EPOCHS = 1e-4, 0.95, 64, 30
POS_M, NEG_M, VAL_BAND, POS_SCALE = 35.0, 100.0, 80, 50.0


def _mod(name: str):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


td, lde = _mod("train_descriptor"), _mod("learned_descriptor_eval")


class PosHead(nn.Module):
    def __init__(self, pos: bool) -> None:
        super().__init__()
        self.pos = pos
        d = 256 + (3 if pos else 0)
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.ReLU(inplace=True), nn.Linear(256, 128))

    def forward(self, feat: torch.Tensor, cent: torch.Tensor) -> torch.Tensor:
        x = torch.cat([feat, cent / POS_SCALE], -1) if self.pos else feat
        y = self.net(x)
        return y / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def scan_desc(head: PosHead, pool: NetVLADPool, feat, cent, mask) -> torch.Tensor:
    return pool(head(feat, cent), mask)


@torch.no_grad()
def all_descs(head, pool, d: dict, dev: str, bs: int = 64) -> torch.Tensor:
    head.eval(); pool.eval()
    out = []
    for a in range(0, len(d["kfs"]), bs):
        sl = slice(a, a + bs)
        f = torch.from_numpy(d["feats"][sl]).to(dev); c = torch.from_numpy(d["cents"][sl]).to(dev)
        m = torch.from_numpy(d["masks"][sl]).to(dev)
        out.append(scan_desc(head, pool, f, c, m))
    return torch.cat(out)


def val_recall(descs: torch.Tensor, kf_xy: np.ndarray) -> tuple[float, float]:
    """loop2 self-retrieval, GT xy (scoring only), |i-j| > VAL_BAND keyframes -> (recall@1, recall@10) within 10 m."""
    D = descs.cpu().numpy()
    n, ok = len(D), np.isfinite(kf_xy).all(1)
    idx = np.arange(n)
    h1 = h10 = used = 0
    for q in np.flatnonzero(ok)[:: max(1, int(ok.sum()) // 1000)]:
        cand = np.flatnonzero((np.abs(idx - q) > VAL_BAND) & ok)
        if not len(cand) or np.linalg.norm(kf_xy[cand] - kf_xy[q], axis=1).min() > 10.0:
            continue
        top = cand[np.argsort(-(D[cand] @ D[q]))[:10]]
        near = np.linalg.norm(kf_xy[top] - kf_xy[q], axis=1) <= 10.0
        used += 1; h1 += near[0]; h10 += near.any()
    return (h1 / used, h10 / used) if used else (0.0, 0.0)


def triplets_for_epoch(descs: dict, xy: dict, rng) -> list:
    """semi-hard triplets over all train trajectories: (traj, a, p, n)."""
    out = []
    for tr, D in descs.items():
        S = (D @ D.T).cpu().numpy()                                 # cosine; unit vectors
        dist = np.linalg.norm(xy[tr][:, None] - xy[tr][None], axis=-1)   # odometry-frame distance
        n = len(D)
        for a in range(n):
            far = np.flatnonzero(dist[a] > NEG_M)
            if not len(far):
                continue
            for off in (-3, -2, -1, 1, 2, 3):
                p = a + off
                if not (0 <= p < n) or dist[a, p] > POS_M:
                    continue
                d_ap = 2 - 2 * S[a, p]
                d_an = 2 - 2 * S[a, far]
                semi = np.flatnonzero(d_an > d_ap)
                j = far[semi[d_an[semi].argmin()]] if len(semi) else far[d_an.argmin()]
                out.append((tr, a, p, int(j)))
    rng.shuffle(out)
    return out


def train_one(name: str, pos: bool, data: dict, xy: dict, kf_xy_val: np.ndarray, dev: str, epochs: int) -> tuple:
    torch.manual_seed(0)
    head, pool = PosHead(pos).to(dev), NetVLADPool().to(dev)
    opt = torch.optim.Adam(list(head.parameters()) + list(pool.parameters()), lr=LR)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, DECAY)
    rng = np.random.default_rng(0)
    tens = {tr: tuple(torch.from_numpy(data[tr][k]).to(dev) for k in ("feats", "cents", "masks")) for tr in TRAIN}
    log = []
    r0 = val_recall(all_descs(head, pool, data[VAL], dev), kf_xy_val)
    print(json.dumps({"run": name, "untrained_val_recall@1/@10": [round(r0[0], 3), round(r0[1], 3)]}), flush=True)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        descs = {tr: all_descs(head, pool, data[tr], dev) for tr in TRAIN}
        trip = triplets_for_epoch(descs, xy, rng)
        head.train(); pool.train()
        losses = []
        for b0 in range(0, len(trip), BATCH):
            b = trip[b0:b0 + BATCH]
            sc = []                                                   # anchor, positive, negative scan batches
            for col in (1, 2, 3):
                F = torch.stack([tens[q[0]][0][q[col]] for q in b]); C = torch.stack([tens[q[0]][1][q[col]] for q in b])
                M = torch.stack([tens[q[0]][2][q[col]] for q in b])
                sc.append(scan_desc(head, pool, F, C, M))
            loss = triplet_loss(*sc)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(float(loss))
        sch.step()
        r = val_recall(all_descs(head, pool, data[VAL], dev), kf_xy_val)
        row = {"run": name, "epoch": ep, "s": round(time.time() - t0), "triplets": len(trip),
               "loss": round(float(np.mean(losses)), 4), "val_r1": round(r[0], 3), "val_r10": round(r[1], 3)}
        log.append(row)
        print(json.dumps(row), flush=True)
    return head, pool, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    repo, dev = a.repo.resolve(), "cuda"
    rfe = lde._load_rfe(repo)
    enc = ClusterAwareEncoder().to(dev).eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
    data = {tr: td.precompute_features(repo, tr, enc, dev) for tr in list(TRAIN) + [VAL]}
    L = max(v["feats"].shape[1] for v in data.values())                  # pad every trajectory to one L_max
    for v in data.values():
        pad = L - v["feats"].shape[1]
        if pad:
            v["feats"] = np.pad(v["feats"], ((0, 0), (0, pad), (0, 0)))
            v["cents"] = np.pad(v["cents"], ((0, 0), (0, pad), (0, 0)))
            v["masks"] = np.pad(v["masks"], ((0, 0), (0, pad)), constant_values=False)
    xy = {tr: data[tr]["poses"][:, :2, 3].astype(np.float64) for tr in TRAIN}
    # val GT positions at the loop2 RIO keyframes (scoring only)
    from core.pipeline.datasets.reference import read_gt_odom
    s = importlib.util.spec_from_file_location("te", repo / "experiments/front_end/traj_eval.py")
    tev = importlib.util.module_from_spec(s); s.loader.exec_module(tev)
    g = read_gt_odom(repo / f"data/ntu4dradlm/{VAL}/gt_odom.txt")
    P = tev.interp_gt(g.t, g.xyz, g.quat_xyzw, data[VAL]["t"])
    kf_xy_val = P[data[VAL]["kfs"], :2, 3]

    models, logs = {}, {}
    for name, pos in (("VLAD_nopos", False), ("VLAD_pos", True)):
        head, pool, log = train_one(name, pos, data, xy, kf_xy_val, dev, a.epochs)
        models[name], logs[name] = (head, pool), log

    # ---- descriptors for the PROTOTYPE keyframes (single Phase 2 frame at the keyframe time) -> distance matrices
    root = repo / "outputs/p5_snail/variants"
    D = {}
    for sess in lde.SESSIONS:
        traj = sess.split("_")[1]
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{traj}_oculii_ro.npz")
        kf = lde.proto_keyframes(z["p"])
        d = rfe.load_cache(repo, traj)
        t2, tk = d["t"], z["t"][kf]
        j = np.clip(np.searchsorted(t2, tk), 1, len(t2) - 1)
        j = np.where(np.abs(t2[j - 1] - tk) < np.abs(t2[j] - tk), j - 1, j)
        D[sess] = {}
        for name, (head, pool) in models.items():
            head.eval(); pool.eval()
            outs = []
            with torch.no_grad():
                for b0 in range(0, len(j), 32):
                    idx = j[b0:b0 + 32]
                    src = rfe.frames(d, idx, dev)
                    e = enc(src, src)
                    outs.append(scan_desc(head, pool, e.cluster_feat_src, e.cluster_cent_src, e.cluster_mask_src).cpu().numpy())
            D[sess][name] = np.concatenate(outs)
    out_dir = root / a.out
    out_dir.mkdir(exist_ok=True)
    for sess in lde.SESSIONS:
        if not (out_dir / sess).exists():
            os.symlink(root / lde.BASE / sess, out_dir / sess)
    reg = root / f"{a.out}_reg"
    if not reg.exists():
        os.symlink(root / f"{lde.BASE}_reg", reg)
    for q in lde.SESSIONS:
        for dn in lde.SESSIONS:
            np.savez_compressed(out_dir / f"dist_{q}__{dn}.npz",
                                **{m: (1.0 - D[q][m] @ D[dn][m].T).astype(np.float32) for m in models})
    (out_dir / "train_logs.json").write_text(json.dumps(logs))
    print(json.dumps({"wrote": a.out, "methods": list(models)}), flush=True)


if __name__ == "__main__":
    main()
