"""Phase 5: place-level test of the cluster descriptors on CENTRED persistent-cluster windows, rotation-invariant aggregation (reference scores only).

Why: forward windows of opposite passes cover disjoint ground, and the registrations available disagree by ~6.5 m on opposite passes, so object-level
association cannot be scored there.  Place level needs no object correspondence.
Per prototype keyframe i: persistent clusters (core.clusters.persistent, K = 5 slots of 10 m keyframes) over the window i-2 .. i+2 in keyframe i's frame
(RIO poses; Phase 2 frames; per-frame clusters from the frozen encoder).  A cluster's descriptor = point-weighted mean of its member points' per-frame cluster
descriptors (frozen encoder / first head / new head).  Place descriptor = range rings (10 rings of 10 m, 0-100 m; invariant to heading, so the ~180 deg of an
opposite pass does not matter): per ring log1p(cluster count) and the mean of the cluster descriptors reduced to 8 dimensions by a PCA fitted on loop1.
Dimensions are z-scored with loop1 statistics, then L2-normalised; distance = 1 - cosine.  GEO = the counts only (pure geometry control).
Written as a variant for recall_k.py (raw top-1 / top-10 by true-heading class).

usage: PYTHONPATH=. python experiments/phase5/centered_place_eval.py --repo . --out az30_rio_win150c100_ctr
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

from core.clusters.persistent import K, persistent_clusters
from core.descriptors import ClusterDescriptor
from core.radar.cluster_encoder import ClusterAwareEncoder

HERE = Path(__file__).resolve().parent


def _mod(name: str):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


pae = _mod("persistent_association_eval")
tcd, lde = pae.tcd, pae.lde
N_RING, RING_M, PCA_D, SLOT_CAP = 10, 10.0, 8, 4000


def build_centered(repo, rfe, enc, heads, dev, s):
    tr = s.split("_")[1]
    z = np.load(repo / f"outputs/p5_snail/cache/ntu_{tr}_oculii_ro.npz")
    d = rfe.load_cache(repo, tr)
    feats, _c, off = tcd.all_frame_clusters(rfe, d, enc, dev)
    Z = {k: pae.embed_all(feats, h, dev) for k, h in heads.items()}
    t2, tp = d["t"], z["t"]
    j = np.clip(np.searchsorted(tp, t2), 0, len(tp) - 1)
    matched = np.abs(tp[j] - t2) < 1e-3
    kf = lde.proto_keyframes(z["p"])
    n = len(kf)
    bounds = np.r_[tp[kf], tp[-1] + 1e-3]
    lo, hi = np.searchsorted(t2, bounds[:-1]), np.searchsorted(t2, bounds[1:])
    uniq = [np.unique(d["cluster_ids"][k][~d["is_dup"][k]]) for k in range(len(t2))]
    out = {"cent": [], "pers": [], "nmem": [], "desc": {k: [] for k in heads}, "R": z["R"][kf], "p": z["p"][kf]}
    half = K // 2
    for i in range(n):
        Ra, pa = z["R"][kf[i]], z["p"][kf[i]]
        slots, gidx = [], []
        for sl in range(K):
            ki = i - half + sl
            P, G = [], []
            if 0 <= ki < n:
                for f in range(lo[ki], hi[ki]):
                    if not matched[f]:
                        continue
                    ok = ~d["is_dup"][f]
                    pts, cid = d["points"][f][ok], d["cluster_ids"][f][ok]
                    P.append(((pts[:, :3] @ z["R"][j[f]].T + z["p"][j[f]]) - pa) @ Ra)
                    G.append(off[f] + np.searchsorted(uniq[f], cid))
            if not P:
                slots.append(np.zeros((0, 5))); gidx.append(np.zeros(0, np.int64)); continue
            P, G = np.concatenate(P), np.concatenate(G)
            if len(P) > SLOT_CAP:
                sel = np.random.default_rng(i * 10 + sl).choice(len(P), SLOT_CAP, replace=False)
                P, G = P[sel], G[sel]
            slots.append(np.concatenate([P, np.zeros((len(P), 2))], axis=1)); gidx.append(G)
        try:
            cl = persistent_clusters(slots, [np.eye(4)] * K)
        except ValueError:
            cl = []
        allg = np.concatenate(gidx)
        out["cent"].append(np.array([c.centroid for c in cl]).reshape(-1, 3))
        out["pers"].append(np.array([c.persistence for c in cl], np.float32))
        out["nmem"].append(np.array([len(c.members) for c in cl], np.int32))
        for k in heads:
            D = np.zeros((len(cl), Z[k].shape[1]), np.float32)
            for q, c in enumerate(cl):
                v = Z[k][allg[c.members]].mean(0)
                D[q] = v / (np.linalg.norm(v) + 1e-12)
            out["desc"][k].append(D)
    return out


def ring_descriptor(cent, desc, pca):
    """[N_RING * (1 + PCA_D)]: per ring log1p(count) and mean of the PCA-reduced cluster descriptor."""
    mu, W = pca
    r = np.linalg.norm(cent[:, :2], axis=1) if len(cent) else np.zeros(0)
    b = np.minimum((r / RING_M).astype(int), N_RING - 1)
    out = np.zeros((N_RING, 1 + PCA_D), np.float32)
    red = (desc - mu) @ W if len(cent) else np.zeros((0, PCA_D))
    for k in range(N_RING):
        m = b == k
        out[k, 0] = np.log1p(m.sum())
        if m.any():
            out[k, 1:] = red[m].mean(0)
    return out.ravel()


def extended(Ssess, i, offsets, k=None):
    """cluster centroids (and descriptors of head k) from the centred windows at keyframes i + 5*o (o in offsets), in keyframe i's frame."""
    n = len(Ssess["cent"])
    Ri, pi = Ssess["R"][i], Ssess["p"][i]
    C, Dd = [], []
    for o in offsets:
        j = i + 5 * o
        if not 0 <= j < n or not len(Ssess["cent"][j]):
            continue
        w = Ssess["cent"][j] @ Ssess["R"][j].T + Ssess["p"][j]
        C.append((w - pi) @ Ri)
        if k is not None:
            Dd.append(Ssess["desc"][k][j])
    return (np.concatenate(C) if C else np.zeros((0, 3))), (np.concatenate(Dd) if Dd else np.zeros((0, 128), np.float32))


WINDOWS = {"W1": (0,), "W3": (-1, 0, 1), "W7": (-3, -2, -1, 0, 1, 2, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-raw", type=Path, default=None, help="directory: save the un-normalised ring descriptors per session")
    ap.add_argument("--zscore", choices=["loop1", "session"], default="loop1", help="statistics of the z-scoring: loop1 (original) or each session's own")
    a = ap.parse_args()
    repo, dev = a.repo.resolve(), "cuda"
    rfe = lde._load_rfe(repo)
    enc = ClusterAwareEncoder().to(dev).eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
    first, new = ClusterDescriptor().to(dev).eval(), ClusterDescriptor().to(dev).eval()
    first.load_state_dict(torch.load(repo / "outputs/phase5/descriptor/run1/last.pt", map_location=dev, weights_only=True)["head"])
    new.load_state_dict(torch.load(repo / "outputs/phase5/descriptor/cluster_run/best.pt", map_location=dev, weights_only=True)["head"])
    heads = {"FROZEN": None, "FIRST": first, "NEW": new}
    S = {}
    for s in lde.SESSIONS:
        t0 = time.time()
        S[s] = build_centered(repo, rfe, enc, heads, dev, s)
        print(json.dumps({"session": s, "keyframes": len(S[s]["cent"]), "clusters_per_keyframe_median": float(np.median([len(c) for c in S[s]["cent"]])), "s": round(time.time() - t0)}), flush=True)
    # PCA of cluster descriptors fitted on loop1 only
    ref = "ntu_loop1_oculii"
    pcas = {}
    for k in heads:
        X = np.concatenate(S[ref]["desc"][k])
        X = X[np.random.default_rng(0).choice(len(X), min(len(X), 200000), replace=False)]
        mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        pcas[k] = (mu, Vt[:PCA_D].T.astype(np.float32))
    D = {s: {} for s in lde.SESSIONS}
    for s in lde.SESSIONS:
        n = len(S[s]["cent"])
        for wn, offs in WINDOWS.items():
            geo = [extended(S[s], i, offs)[0] for i in range(n)]
            D[s][f"GEO_{wn}"] = np.stack([ring_descriptor(c, np.zeros((len(c), 1)), (np.zeros(1), np.zeros((1, PCA_D), np.float32)))[:: 1 + PCA_D] for c in geo])
            for k in heads:
                rows = []
                for i in range(n):
                    c, dsc = extended(S[s], i, offs, k)
                    rows.append(ring_descriptor(c, dsc, pcas[k]))
                D[s][f"{k}_RING_{wn}"] = np.stack(rows)
    if a.save_raw is not None:
        a.save_raw.mkdir(parents=True, exist_ok=True)
        for s in lde.SESSIONS:
            np.savez(a.save_raw / f"ring_raw_{s}.npz", **D[s])
    # z-score (loop1 statistics by default, or each session's own), L2-normalise
    for m in D[ref]:
        mu, sd = D[ref][m].mean(0), D[ref][m].std(0) + 1e-6
        for s in lde.SESSIONS:
            if a.zscore == "session":
                mu, sd = D[s][m].mean(0), D[s][m].std(0) + 1e-6
            X = (D[s][m] - mu) / sd
            D[s][m] = (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    root = repo / "outputs/p5_snail/variants"
    out_dir = root / a.out
    out_dir.mkdir(exist_ok=True)
    for s in lde.SESSIONS:
        if not (out_dir / s).exists():
            os.symlink(root / lde.BASE / s, out_dir / s)
    if not (root / f"{a.out}_reg").exists():
        os.symlink(root / f"{lde.BASE}_reg", root / f"{a.out}_reg")
    for q in lde.SESSIONS:
        for dn in lde.SESSIONS:
            np.savez_compressed(out_dir / f"dist_{q}__{dn}.npz", **{m: (1.0 - D[q][m] @ D[dn][m].T).astype(np.float32) for m in D[q]})
    print(json.dumps({"wrote": a.out, "methods": list(D[ref])}), flush=True)


if __name__ == "__main__":
    main()
