"""Phase 7 (guideline baselines / ablations): the cluster descriptor head of train_cluster_descriptor.py trained with three label sources, scored by the SAME cluster-association scorer and the SAME test pairs.

  selfsup    positives = the same physical cluster 1..16 frames later through the RIO odometry chain (no reference; the committed Phase 5 method, reproduced here)
  supervised positives from REFERENCE poses (gt_odom): the same physical cluster in any frame within 8 m of the anchor frame, including revisits after any time gap
             (the labels the self-supervised method does not have; this is the guideline's "supervised-triplet" baseline, with the committed InfoNCE loss in place of a triplet loss: the
             loss is the same for the three variants, only the labels differ, so the comparison measures the label source)
  random     ablation (b), "remove self-supervised mining -> random pairs": the positive is a RANDOM cluster of a frame 1..16 frames later
  untrained  the frozen encoder, no head (reference line)

Selection and test exactly as in train_cluster_descriptor.py (val loop1<->loop2, test loop2->loop3 and loop3->loop2, top-1 over all candidates and gated to 15 m, same seed 0).
Output: outputs/phase7/descriptor_variants/results/variants.json

usage (repo root): PYTHONPATH=. python experiments/phase5/train_cluster_descriptor_variants.py --repo .
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core.descriptors import ClusterDescriptor
from core.descriptors.triplet_loss import triplet_loss
from core.pipeline.datasets.reference import read_gt_odom
from core.radar.cluster_encoder import ClusterAwareEncoder

HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


tcd = _load(HERE / "train_cluster_descriptor.py", "tcd")
te = _load(HERE.parent / "front_end" / "traj_eval.py", "te")
GT_RADIUS_M, MAX_PER_FRAME, EXCLUDE_FRAMES = 8.0, 4, 16


def gt_positive_pairs(cents, off, T_lidar_world, E, ok, rng):
    """supervised labels: (anchor, positive, positive frame); world centroids from the reference pose of each frame (T [F,4,4] lidar pose, E radar->lidar)"""
    nf = len(off) - 1
    world = np.zeros_like(cents)
    for k in range(nf):
        if off[k + 1] > off[k] and ok[k]:
            pl = cents[off[k]:off[k + 1]] @ E[:3, :3].T + E[:3, 3]
            world[off[k]:off[k + 1]] = pl @ T_lidar_world[k][:3, :3].T + T_lidar_world[k][:3, 3]
    pos = T_lidar_world[:, :3, 3]
    A, P, PF = [], [], []
    for k in range(nf):
        if not ok[k]:
            continue
        d = np.linalg.norm(pos - pos[k], axis=1)
        cand = np.flatnonzero((d <= GT_RADIUS_M) & ok & (np.abs(np.arange(nf) - k) >= 1))
        if len(cand) > MAX_PER_FRAME:
            cand = rng.choice(cand, MAX_PER_FRAME, replace=False)
        wa = world[off[k]:off[k + 1]]
        for k2 in cand:
            wb = world[off[k2]:off[k2 + 1]]
            if not len(wa) or not len(wb):
                continue
            D = np.linalg.norm(wa[:, None] - wb[None], axis=-1)
            o = np.argsort(D, axis=1)
            j0 = o[:, 0]
            d0 = D[np.arange(len(wa)), j0]
            amb = (D[np.arange(len(wa)), o[:, 1]] <= tcd.MATCH_M) if D.shape[1] > 1 else np.zeros(len(wa), bool)
            for i in np.flatnonzero((d0 <= tcd.MATCH_M) & ~amb):
                A.append(off[k] + i); P.append(off[k2] + j0[i]); PF.append(k2)
    return np.array(A), np.array(P), np.array(PF)


def random_positive_pairs(cents, off, A_self, PF_self, rng):
    """ablation (b): same anchors and same positive frames as the self-supervised pairs, but the 'positive' cluster is a random cluster of that frame"""
    P = np.empty_like(A_self)
    for n, (pf) in enumerate(PF_self):
        P[n] = off[pf] + rng.integers(0, off[pf + 1] - off[pf])
    return P


def train(label, Fall, foff, A_all, P_all, PF_all, val, test, base_val, dev, epochs, loss_kind="infonce", seed=0):
    torch.manual_seed(seed)
    cnt = foff[1:] - foff[:-1]
    Lmax = int(cnt.max())
    ar = torch.arange(Lmax, device=dev)
    head = ClusterDescriptor().to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=tcd.LR)
    best = (-1.0, None, -1)
    log = []
    for ep in range(1, epochs + 1):
        t0, losses = time.time(), []
        head.train()
        for _ in range(tcd.STEPS):
            i = torch.randint(0, len(A_all), (tcd.BATCH,), device=dev)
            ai, pi, pf = A_all[i], P_all[i], PF_all[i]
            za = head(Fall[ai])
            cand = foff[pf][:, None] + ar[None]
            valid = ar[None] < cnt[pf][:, None]
            Zc = head(Fall[cand.clamp(max=len(Fall) - 1)])
            tgt = pi - foff[pf]
            if loss_kind == "infonce":
                logits = torch.einsum("bd,bld->bl", za, Zc) / tcd.TAU
                logits = logits.masked_fill(~valid, float("-inf"))
                loss = F.cross_entropy(logits, tgt)
            else:                                                            # triplet (GUIDELINE margin 0.3, core/descriptors/triplet_loss.py), hardest negative among the positive frame's other clusters
                zn_all, zan = F.normalize(Zc, dim=-1), F.normalize(za, dim=-1)
                sim = torch.einsum("bd,bld->bl", zan, zn_all).masked_fill(~valid, float("-inf"))
                sim = sim.scatter(1, tgt[:, None], float("-inf"))
                hard = sim.argmax(1)
                has = torch.isfinite(sim.max(1).values)
                b = torch.arange(len(tgt), device=dev)
                loss = triplet_loss(zan[has], zn_all[b, tgt][has], zn_all[b, hard][has])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(float(loss))
        head.eval()
        vs = [tcd.score(v, head, dev) for v in val]
        v_all = float(np.mean([x[0] for x in vs]))
        log.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "val_top1_all": [x[0] for x in vs], "val_mean": round(v_all, 3)})
        print(json.dumps({"variant": label, **log[-1], "s": round(time.time() - t0)}), flush=True)
        if v_all > best[0]:
            best = (v_all, {k: v.clone() for k, v in head.state_dict().items()}, ep)
    head.load_state_dict(best[1])
    head.eval()
    return {"best_epoch_by_val": best[2], "best_val_mean": round(best[0], 3), "test (top1_all, top1_gated, n) loop2->loop3, loop3->loop2": [tcd.score(t, head, dev) for t in test]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=tcd.EPOCHS)
    ap.add_argument("--variants", nargs="+", default=["selfsup", "supervised", "random"])
    ap.add_argument("--losses", nargs="+", default=["infonce", "triplet"])
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    repo, dev = a.repo.resolve(), "cuda"
    rfe, E = tcd.lde._load_rfe(repo), tcd.inv._livox_extrinsic(repo)
    enc = ClusterAwareEncoder().to(dev).eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
    val = [tcd.build_assoc(repo, rfe, enc, dev, A, B, E) for A, B in tcd.VAL_PAIRS]
    test = [tcd.build_assoc(repo, rfe, enc, dev, A, B, E) for A, B in tcd.TEST_PAIRS]
    base_val = [tcd.score(v, None, dev) for v in val]
    untrained = [tcd.score(t, None, dev) for t in test]
    print(json.dumps({"untrained_frozen_encoder_test": untrained}), flush=True)

    sets = {v: dict(f=[], foff=[], A=[], P=[], PF=[]) for v in a.variants}
    cshift = fshift = 0
    rng = np.random.default_rng(0)
    counts = {}
    for tr in tcd.TRAIN:
        d = rfe.load_cache(repo, tr)
        f, c, off = tcd.all_frame_clusters(rfe, d, enc, dev)
        z = np.load(repo / f"outputs/front_end/rio/ntu_{tr}.npz")
        As, Ps, PFs = tcd.mine_frame_pairs(c, off, z["R"], z["p"], d["t"], d["ok"])
        g = read_gt_odom(repo / f"data/ntu4dradlm/{tr}/gt_odom.txt")
        T = te.interp_gt(g.t, g.xyz, g.quat_xyzw, d["t"])
        okg = d["ok"] & np.isfinite(T).all(axis=(1, 2))
        Ag, Pg, PFg = gt_positive_pairs(c, off, np.nan_to_num(T), E, okg, rng)
        Ar, Pr = As, random_positive_pairs(c, off, As, PFs, rng)
        counts[tr] = {"clusters": int(len(f)), "selfsup_pairs": int(len(As)), "supervised_pairs": int(len(Ag)), "random_pairs": int(len(Ar))}
        print(json.dumps({"train_session": tr, **counts[tr]}), flush=True)
        for v, (A_, P_, PF_) in {"selfsup": (As, Ps, PFs), "supervised": (Ag, Pg, PFg), "random": (Ar, Pr, PFs)}.items():
            if v in sets:
                s = sets[v]
                s["f"].append(f); s["foff"].append(off[:-1] + cshift)
                s["A"].append(A_ + cshift); s["P"].append(P_ + cshift); s["PF"].append(PF_ + fshift)
        cshift += len(f); fshift += len(d["t"])
    out = {"untrained_frozen_encoder_test": untrained, "train_counts": counts, "variants": {}}
    for v in a.variants:
        s = sets[v]
        Fall = torch.from_numpy(np.concatenate(s["f"])).to(dev)
        foff = torch.from_numpy(np.concatenate(s["foff"] + [np.array([cshift])])).to(dev)
        A_all, P_all, PF_all = (torch.from_numpy(np.concatenate(s[k])).to(dev) for k in ("A", "P", "PF"))
        for lk in a.losses:
            runs = [train(f"{v}/{lk}/seed{sd}", Fall, foff, A_all, P_all, PF_all, val, test, base_val, dev, a.epochs, lk, sd) for sd in range(a.seeds)]
            tk = "test (top1_all, top1_gated, n) loop2->loop3, loop3->loop2"
            m = lambda i, j: [round(float(np.mean([r[tk][i][j] for r in runs])), 3), round(float(np.std([r[tk][i][j] for r in runs])), 3)]
            out["variants"][f"{v}/{lk}"] = {"pairs": int(len(A_all)), "seeds": a.seeds, "top1_all mean,std loop2->loop3": m(0, 0), "top1_all mean,std loop3->loop2": m(1, 0),
                                            "top1_gated mean,std loop2->loop3": m(0, 1), "top1_gated mean,std loop3->loop2": m(1, 1), "runs": runs}
        d_out = repo / "outputs/phase7/descriptor_variants/results"
        d_out.mkdir(parents=True, exist_ok=True)
        (d_out / "variants.json").write_text(json.dumps(out))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
