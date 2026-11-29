"""Phase 5 step 5.4 (cluster level): train the cluster descriptor head on cluster association, select it on cluster association.

Why: scan-level retrieval is solved by geometry (plain polar histogram top-10 0.94-0.98), and the first head (train_descriptor.py) did not improve on the
frozen encoder at the task descriptors exist for (finding the same physical cluster in another session).  Here the objective and the selection metric are
that task (experiments/phase5/cluster_association_eval.py).

Training (no reference): per-frame clusters of loop1 / nyl / garden from the frozen Phase 2 encoder (ntu_icp_full).  Positive = the same physical cluster in
a frame 1..16 frames later (about 0.5-8 m of path): centroids carried by the RIO odometry chain (accurate at this range) agree within 1 m and the match is
unambiguous.  Loss = InfoNCE (tau 0.1): the anchor's cluster against ALL clusters of the positive's frame (the ranking the evaluation asks for).
Head = core ClusterDescriptor (256 -> 128).  Adam 3e-4.

Selection: val cluster-association top-1 (all candidates) on loop1->loop2 and loop2->loop1 (mean).  Test (never used for any choice): loop2->loop3, loop3->loop2.
Pre-declared pass criterion: test top-1 (all candidates) >= frozen encoder + 0.05 in BOTH directions, gated top-1 not below the frozen encoder.
The scorer is checked against the committed baselines (frozen encoder 0.636 / 0.570; first head 0.575 / 0.565) before the result is trusted.

usage: PYTHONPATH=. python experiments/phase5/train_cluster_descriptor.py --repo .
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
from core.radar.cluster_encoder import ClusterAwareEncoder

HERE = Path(__file__).resolve().parent


def _mod(name: str):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


lde, inv = _mod("learned_descriptor_eval"), _mod("invariance_eval")
TRAIN = ("loop1", "nyl", "garden")
VAL_PAIRS = (("ntu_loop1_oculii", "ntu_loop2_oculii"), ("ntu_loop2_oculii", "ntu_loop1_oculii"))
TEST_PAIRS = (("ntu_loop2_oculii", "ntu_loop3_oculii"), ("ntu_loop3_oculii", "ntu_loop2_oculii"))
DELTAS, MATCH_M, TAU, LR, BATCH, STEPS, EPOCHS = (1, 2, 4, 8, 16), 1.0, 0.1, 3e-4, 256, 500, 20
TRUE_M, GATE_M = 2.0, 15.0


# ---------------------------------------------------------------------------- training data
@torch.no_grad()
def all_frame_clusters(rfe, d: dict, enc, dev: str, batch: int = 32):
    """-> feats [N,256], cents [N,3], off [F+1] (cluster ranges per frame), from the frozen encoder."""
    nf = len(d["t"])
    feats, cents, counts = [], [], np.zeros(nf, np.int64)
    for a in range(0, nf, batch):
        idx = np.arange(a, min(a + batch, nf))
        src = rfe.frames(d, idx, dev)
        e = enc(src, src)
        m = e.cluster_mask_src
        for b in range(len(idx)):
            mb = m[b]
            counts[idx[b]] = int(mb.sum())
            feats.append(e.cluster_feat_src[b][mb].cpu().numpy())
            cents.append(e.cluster_cent_src[b][mb].cpu().numpy())
    off = np.r_[0, np.cumsum(counts)]
    return np.concatenate(feats).astype(np.float32), np.concatenate(cents).astype(np.float32), off


def mine_frame_pairs(cents, off, R, p, t, ok):
    """(anchor idx, positive idx, positive frame) with centroid agreement < MATCH_M after the odometry chain, unambiguous."""
    nf = len(off) - 1
    world = np.zeros_like(cents)
    for k in range(nf):
        if off[k + 1] > off[k]:
            world[off[k]:off[k + 1]] = cents[off[k]:off[k + 1]] @ R[k].T + p[k]
    A, P, PF = [], [], []
    for dl in DELTAS:
        for k in range(nf - dl):
            if not (ok[k] and ok[k + dl]) or t[k + dl] - t[k] > 2.0:
                continue
            wa, wb = world[off[k]:off[k + 1]], world[off[k + dl]:off[k + dl + 1]]
            if not len(wa) or not len(wb):
                continue
            D = np.linalg.norm(wa[:, None] - wb[None], axis=-1)
            o = np.argsort(D, axis=1)
            j0 = o[:, 0]
            d0 = D[np.arange(len(wa)), j0]
            amb = (D[np.arange(len(wa)), o[:, 1]] <= MATCH_M) if D.shape[1] > 1 else np.zeros(len(wa), bool)
            for i in np.flatnonzero((d0 <= MATCH_M) & ~amb):
                A.append(off[k] + i); P.append(off[k + dl] + j0[i]); PF.append(k + dl)
    return np.array(A), np.array(P), np.array(PF)


# ---------------------------------------------------------------------------- association scorer (same definition as cluster_association_eval.py)
@torch.no_grad()
def frame_feats(rfe, d, k, enc, dev):
    src = rfe.frames(d, np.array([k]), dev)
    e = enc(src, src)
    m = e.cluster_mask_src[0]
    return e.cluster_feat_src[0][m].cpu().numpy(), e.cluster_cent_src[0][m].cpu().numpy()


def world2d(E, cent, xy, yaw):
    pp = E[:3, :3] @ cent.T + E[:3, 3:4]
    Rm = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return (Rm @ pp[:2]).T + xy


def build_assoc(repo, rfe, enc, dev, A, B, E):
    D = {}
    for s in (A, B):
        tr = s.split("_")[1]
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{tr}_oculii_ro.npz")
        kf = lde.proto_keyframes(z["p"])
        d = rfe.load_cache(repo, tr)
        t2, tk = d["t"], z["t"][kf]
        j = np.clip(np.searchsorted(t2, tk), 1, len(t2) - 1)
        j = np.where(np.abs(t2[j - 1] - tk) < np.abs(t2[j] - tk), j - 1, j)
        gt = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
        D[s] = dict(d=d, j=j, xy=gt["xy"], yaw=gt["yaw"])
    a, b = D[A], D[B]
    dd = np.linalg.norm(a["xy"][:, None] - b["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (b["yaw"][nn] - a["yaw"])))))
    items = []
    for q in np.flatnonzero((dd.min(1) <= 10.0) & (rel < 45)):
        fq, cq = frame_feats(rfe, a["d"], a["j"][q], enc, dev)
        fd, cd = frame_feats(rfe, b["d"], b["j"][nn[q]], enc, dev)
        if not len(cq) or not len(cd):
            continue
        dist = np.linalg.norm(world2d(E, cq, a["xy"][q], a["yaw"][q])[:, None] - world2d(E, cd, b["xy"][nn[q]], b["yaw"][nn[q]])[None], axis=-1)
        rows = [(c, dist[c] <= TRUE_M, dist[c] <= GATE_M) for c in range(len(dist)) if dist[c].min() <= TRUE_M]
        if rows:
            items.append((fq, fd, rows))
    return items


@torch.no_grad()
def score(items, head, dev):
    ok_all = ok_gate = n = 0
    for fq, fd, rows in items:
        q, dd = torch.from_numpy(fq).to(dev), torch.from_numpy(fd).to(dev)
        if head is not None:
            q, dd = head(q), head(dd)
        q, dd = F.normalize(q, dim=-1), F.normalize(dd, dim=-1)
        S = (q @ dd.T).cpu().numpy()
        for c, truth, gate in rows:
            n += 1
            ok_all += truth[S[c].argmax()]
            ok_gate += truth[np.where(gate, S[c], -9).argmax()]
    return round(ok_all / n, 3), round(ok_gate / n, 3), n


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default="cluster_run")
    a = ap.parse_args()
    repo, dev = a.repo.resolve(), "cuda"
    torch.manual_seed(0)
    rfe = lde._load_rfe(repo)
    E = inv._livox_extrinsic(repo)
    enc = ClusterAwareEncoder().to(dev).eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
    old = ClusterDescriptor().to(dev).eval()
    old.load_state_dict(torch.load(repo / "outputs/phase5/descriptor/run1/last.pt", map_location=dev, weights_only=True)["head"])

    # ---- scorer sets + correctness check against the committed baselines
    val = [build_assoc(repo, rfe, enc, dev, A, B, E) for A, B in VAL_PAIRS]
    test = [build_assoc(repo, rfe, enc, dev, A, B, E) for A, B in TEST_PAIRS]
    base = {"frozen_encoder": [score(t, None, dev) for t in test], "first_head": [score(t, old, dev) for t in test]}
    print(json.dumps({"scorer_check_test_pairs(top1_all, top1_gated, n)": base,
                      "committed_expected": {"frozen_encoder": "0.636/0.717 n445, 0.570/0.667 n651", "first_head": "0.575/0.685, 0.565/0.668"}}), flush=True)
    val_base = [score(v, None, dev) for v in val]

    # ---- training data
    feats, foffs, As, Ps, PFs = [], [], [], [], []
    cshift = fshift = 0                                    # running cluster / frame offsets across sessions
    for tr in TRAIN:
        d = rfe.load_cache(repo, tr)
        f, c, off = all_frame_clusters(rfe, d, enc, dev)
        z = np.load(repo / f"outputs/front_end/rio/ntu_{tr}.npz")
        assert len(z["t"]) == len(d["t"]), (tr, len(z["t"]), len(d["t"]))
        A_, P_, PF_ = mine_frame_pairs(c, off, z["R"], z["p"], d["t"], d["ok"])
        print(json.dumps({"train_session": tr, "frames": int(len(d["t"])), "clusters": int(len(f)), "positive_pairs": int(len(A_))}), flush=True)
        feats.append(f)
        foffs.append(off[:-1] + cshift)                    # global cluster index where each frame's clusters start
        As.append(A_ + cshift); Ps.append(P_ + cshift); PFs.append(PF_ + fshift)   # PF_ = frame id within the session
        cshift += len(f); fshift += len(d["t"])
    shift = cshift
    Fall = torch.from_numpy(np.concatenate(feats)).to(dev)
    foff = torch.from_numpy(np.concatenate(foffs + [np.array([shift])])).to(dev)         # global frame start offsets (+ end)
    cnt = foff[1:] - foff[:-1]
    Lmax = int(cnt.max())
    A_all, P_all, PF_all = (torch.from_numpy(np.concatenate(x)).to(dev) for x in (As, Ps, PFs))
    print(json.dumps({"total_positive_pairs": int(len(A_all)), "Lmax": Lmax}), flush=True)

    head = ClusterDescriptor().to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    log, best = [], (-1.0, None, -1)
    ar = torch.arange(Lmax, device=dev)
    for ep in range(1, a.epochs + 1):
        t0, losses = time.time(), []
        head.train()
        for _ in range(STEPS):
            i = torch.randint(0, len(A_all), (BATCH,), device=dev)
            ai, pi, pf = A_all[i], P_all[i], PF_all[i]
            za = head(Fall[ai])                                              # [B,128]
            cand = foff[pf][:, None] + ar[None]                              # [B,Lmax]
            valid = ar[None] < cnt[pf][:, None]
            Zc = head(Fall[cand.clamp(max=len(Fall) - 1)])                   # [B,Lmax,128]
            logits = torch.einsum("bd,bld->bl", za, Zc) / TAU
            logits = logits.masked_fill(~valid, float("-inf"))
            loss = F.cross_entropy(logits, pi - foff[pf])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(float(loss))
        head.eval()
        vs = [score(v, head, dev) for v in val]
        v_all = float(np.mean([x[0] for x in vs]))
        row = {"epoch": ep, "s": round(time.time() - t0), "loss": round(float(np.mean(losses)), 4), "val_top1_all": [x[0] for x in vs], "val_top1_gated": [x[1] for x in vs], "val_mean": round(v_all, 3)}
        log.append(row); print(json.dumps(row), flush=True)
        if v_all > best[0]:
            best = (v_all, {k: v.clone() for k, v in head.state_dict().items()}, ep)
    head.load_state_dict(best[1])
    head.eval()
    res = [score(t, head, dev) for t in test]
    out = {"val_untrained_frozen_encoder": val_base, "best_epoch_by_val": best[2], "best_val_mean": round(best[0], 3),
           "TEST (top1_all, top1_gated, n)": {"frozen_encoder": base["frozen_encoder"], "first_head": base["first_head"], "new_head": res}}
    gain = [res[k][0] - base["frozen_encoder"][k][0] for k in range(2)]
    gate_ok = [bool(res[k][1] >= base["frozen_encoder"][k][1]) for k in range(2)]
    out["criterion"] = {"gain_top1_all_vs_frozen_encoder": [round(g, 3) for g in gain], "gated_not_below": gate_ok,
                        "verdict": "PASS" if all(g >= 0.05 for g in gain) and all(gate_ok) else "FAIL"}
    print(json.dumps(out), flush=True)
    d_out = repo / "outputs/phase5/descriptor" / a.out
    d_out.mkdir(parents=True, exist_ok=True)
    torch.save({"head": best[1], "epoch": best[2]}, d_out / "best.pt")
    (d_out / "train_log.json").write_text(json.dumps({"log": log, "result": out}))


if __name__ == "__main__":
    main()
