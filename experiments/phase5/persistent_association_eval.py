"""Phase 5: cluster association on PERSISTENT clusters, opposite passes aligned by the prototype's registration (reference only selects / scores).

Persistent clusters (core.clusters.persistent: K = 5 slots of 10 m keyframes, HDBSCAN, persistence >= 0.4) are built from the Phase 2 frames' points in each
anchor keyframe's frame with the RIO poses.  A persistent cluster's descriptor = the normalised mean, over its member points, of the descriptor of the
per-frame cluster each point belongs to (point-weighted: the design's persistence-weighted mean).  Descriptors: frozen encoder, first head, new head.

Alignment of a revisit (query keyframe q, database keyframe c):
  same-direction: reference alignment (keyframes_gt, validated earlier: 0.84 true-match share vs 0.065 shifted);
  opposite:       the prototype's registration refpose_wide (x_c = R(rot) x_q + shift, geometry only, no reference); the reference only SELECTS which
                  candidate of the registration's top-K is the true place, and scores.  Control: the registration to a WRONG candidate (> 60 m away).
A q-cluster has a true match if a c-cluster lies within 3 m after alignment; top-1 by cosine among c-clusters within 15 m.  Rule fixed before running:
opposite-direction scores are read only if the true-match share with the real candidate is >= 3x the wrong-candidate control.
The rotation sign convention of the registration is chosen on the same-direction pairs (labels trusted) only.

usage: PYTHONPATH=. python experiments/phase5/persistent_association_eval.py --repo .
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

from core.clusters.persistent import K, persistent_clusters
from core.descriptors import ClusterDescriptor
from core.radar.cluster_encoder import ClusterAwareEncoder

HERE = Path(__file__).resolve().parent


def _mod(name: str):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


tcd = _mod("train_cluster_descriptor")
lde, inv = tcd.lde, tcd.inv
SLOT_CAP, TRUE_M, GATE_M = 4000, 3.0, 15.0


@torch.no_grad()
def embed_all(feats, head, dev):
    x = torch.from_numpy(feats).to(dev)
    return F.normalize(head(x) if head is not None else x, dim=-1).cpu().numpy()


def build_session(repo, rfe, enc, heads, dev, s):
    tr = s.split("_")[1]
    z = np.load(repo / f"outputs/p5_snail/cache/ntu_{tr}_oculii_ro.npz")
    d = rfe.load_cache(repo, tr)
    feats, _cents, off = tcd.all_frame_clusters(rfe, d, enc, dev)
    Z = {k: embed_all(feats, h, dev) for k, h in heads.items()}
    t2, tp = d["t"], z["t"]
    j = np.clip(np.searchsorted(tp, t2), 0, len(tp) - 1)
    matched = np.abs(tp[j] - t2) < 1e-3
    kf = lde.proto_keyframes(z["p"])
    tk = tp[kf]
    # ---- check: per-frame valid cluster ids map to the encoder's cluster list (count per frame)
    bad = 0
    uniq = []
    for k in range(len(t2)):
        ok = ~d["is_dup"][k]
        u = np.unique(d["cluster_ids"][k][ok])
        uniq.append(u)
        bad += int(len(u) != off[k + 1] - off[k])
    out = {"cent": [], "desc": {k: [] for k in heads}, "persist": []}
    n_kf = len(kf) - K + 1
    bounds = np.r_[tk, tp[-1] + 1e-3]
    lo, hi = np.searchsorted(t2, bounds[:-1]), np.searchsorted(t2, bounds[1:])
    for i in range(n_kf):
        a = int(j[min(lo[i], len(j) - 1)])
        Ra, pa = z["R"][kf[i]], z["p"][kf[i]]
        slots, gidx = [], []
        for sl in range(K):
            P, G = [], []
            for f in range(lo[i + sl], hi[i + sl]):
                if not matched[f]:
                    continue
                ok = ~d["is_dup"][f]
                pts = d["points"][f][ok]
                cid = d["cluster_ids"][f][ok]
                w = pts[:, :3] @ z["R"][j[f]].T + z["p"][j[f]]
                local = (w - pa) @ Ra
                P.append(local)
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
        allg = np.concatenate(gidx) if gidx else np.zeros(0, np.int64)
        cent = np.array([c.centroid for c in cl]).reshape(-1, 3)
        out["cent"].append(cent)
        out["persist"].append(np.array([c.persistence for c in cl]))
        for k in heads:
            D = np.zeros((len(cl), Z[k].shape[1]), np.float32)
            for n, c in enumerate(cl):
                v = Z[k][allg[c.members]].mean(0)
                D[n] = v / (np.linalg.norm(v) + 1e-12)
            out["desc"][k].append(D)
    gt = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
    out.update(xy=gt["xy"], yaw=gt["yaw"], n_kf=n_kf, frames_bad_mapping=bad, frames=len(t2))
    return out


def rot2(deg, sign):
    a = np.radians(sign * deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def score_pair(SA, SB, q, c, mapper, heads, rng, E):
    """persistent clusters of window q (A) vs window c (B); mapper(cent_xy_in_q) -> position in c's frame (xy)."""
    ca, cb = SA["cent"][q], SB["cent"][c]
    if len(ca) < 3 or len(cb) < 3:
        return None
    D = np.linalg.norm(mapper(ca)[:, None] - cb[None, :, :2], axis=-1)
    rows = []
    for r in np.flatnonzero(D.min(1) <= TRUE_M):
        truth, gate = D[r] <= TRUE_M, D[r] <= GATE_M
        res = {"rand": truth.sum() / gate.sum()}
        for k in heads:
            s = SB["desc"][k][c] @ SA["desc"][k][q][r]
            res[k] = float(truth[np.where(gate, s, -9).argmax()])
        rows.append(res)
    return len(ca), int((D.min(1) <= TRUE_M).sum()), rows


def world_mapper(SA, SB, q, c, E):
    def m(cent):
        wa = tcd.world2d(E, cent, SA["xy"][q], SA["yaw"][q])
        # to B's anchor frame in reference coordinates: compare in world, so return world positions and let caller use B world
        return wa
    return m


def evaluate(repo, SA, SB, name, label, heads, rng, E, reg_dir, A, B, sign):
    dd = np.linalg.norm(SA["xy"][:SA["n_kf"], None] - SB["xy"][None, :SB["n_kf"]], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (SB["yaw"][nn] - SA["yaw"][:SA["n_kf"]])))))
    sel = np.flatnonzero((dd.min(1) <= 10.0) & ((rel < 45) if label == "same" else (rel > 135)))
    acc = {"real": [], "wrong": []}
    shares = {"real": [], "wrong": [], "ref_aligned_same": []}
    n_with_cand = n_used = 0
    if label == "opp" or label == "same_reg":
        rp = np.load(reg_dir / f"refpose_wide_{A}__{B}.npz")
    for q in sel:
        c = int(nn[q])
        if label == "same":                                             # reference alignment (world), validated earlier
            wa = tcd.world2d(E, SA["cent"][q], SA["xy"][q], SA["yaw"][q]) if len(SA["cent"][q]) else None
            wb = tcd.world2d(E, SB["cent"][c], SB["xy"][c], SB["yaw"][c]) if len(SB["cent"][c]) else None
            if wa is None or wb is None or len(wa) < 3 or len(wb) < 3:
                continue
            D = np.linalg.norm(wa[:, None] - wb[None], axis=-1)
            shares["real"].append(float((D.min(1) <= TRUE_M).mean()))
            n_used += 1
            for r in np.flatnonzero(D.min(1) <= TRUE_M):
                truth, gate = D[r] <= TRUE_M, D[r] <= GATE_M
                res = {"rand": truth.sum() / gate.sum()}
                for k in heads:
                    s = SB["desc"][k][c] @ SA["desc"][k][q][r]
                    res[k] = float(truth[np.where(gate, s, -9).argmax()])
                acc["real"].append(res)
            continue
        # opposite: registration to the true candidate (selected with the reference) and to a wrong candidate (control)
        cand = rp["cand"][q]
        gtd = np.linalg.norm(SB["xy"][cand.clip(max=len(SB["xy"]) - 1)] - SA["xy"][q], axis=1)
        for kind, pickmask in (("real", gtd <= 10.0), ("wrong", gtd > 60.0)):
            idx = np.flatnonzero(pickmask & (cand < SB["n_kf"]))
            if not len(idx):
                continue
            kk = idx[np.argmin(gtd[idx])] if kind == "real" else idx[0]
            cc = int(cand[kk])
            Rm, sh = rot2(float(rp["rot_deg"][q, kk]), sign), rp["shift_m"][q, kk]
            if len(SA["cent"][q]) < 3 or len(SB["cent"][cc]) < 3:
                continue
            mapped = SA["cent"][q][:, :2] @ Rm.T + sh
            D = np.linalg.norm(mapped[:, None] - SB["cent"][cc][None, :, :2], axis=-1)
            shares[kind].append(float((D.min(1) <= TRUE_M).mean()))
            if kind == "real":
                n_used += 1
            for r in np.flatnonzero(D.min(1) <= TRUE_M):
                truth, gate = D[r] <= TRUE_M, D[r] <= GATE_M
                res = {"rand": truth.sum() / gate.sum()}
                for k in heads:
                    s = SB["desc"][k][cc] @ SA["desc"][k][q][r]
                    res[k] = float(truth[np.where(gate, s, -9).argmax()])
                acc[kind].append(res)
    f = lambda v: round(float(np.mean(v)), 3) if len(v) else None
    out = {"pair": name, "class": label, "revisits": int(len(sel)), "revisits_scored_real": n_used,
           "share_with_true_match_real": f(shares["real"]), "share_with_true_match_wrong_control": f(shares["wrong"]),
           "control_pairs": len(shares["wrong"])}
    for kind in ("real", "wrong"):
        rows = acc[kind]
        out[f"clusters_{kind}"] = len(rows)
        out[f"top1_gated_{kind}"] = {k: f([r[k] for r in rows]) for k in list(heads) + ["rand"]} if rows else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    a = ap.parse_args()
    repo, dev = a.repo.resolve(), "cuda"
    rfe = lde._load_rfe(repo)
    E = inv._livox_extrinsic(repo)
    enc = ClusterAwareEncoder().to(dev).eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
    first, new = ClusterDescriptor().to(dev).eval(), ClusterDescriptor().to(dev).eval()
    first.load_state_dict(torch.load(repo / "outputs/phase5/descriptor/run1/last.pt", map_location=dev, weights_only=True)["head"])
    new.load_state_dict(torch.load(repo / "outputs/phase5/descriptor/cluster_run/best.pt", map_location=dev, weights_only=True)["head"])
    heads = {"frozen_encoder": None, "first_head": first, "new_head": new}
    S = {}
    for s in lde.SESSIONS:
        t0 = time.time()
        S[s] = build_session(repo, rfe, enc, heads, dev, s)
        pc = np.array([len(c) for c in S[s]["cent"]])
        print(json.dumps({"session": s, "anchor_keyframes": S[s]["n_kf"], "persistent_clusters_per_keyframe_median": float(np.median(pc)),
                          "frames_where_cluster_count_mismatched_encoder": S[s]["frames_bad_mapping"], "frames": S[s]["frames"], "s": round(time.time() - t0)}), flush=True)
    reg_dir = repo / f"outputs/p5_snail/variants/{lde.BASE}_reg"
    rng = np.random.default_rng(0)
    for A, B, lab in (("ntu_loop2_oculii", "ntu_loop3_oculii", "same"), ("ntu_loop3_oculii", "ntu_loop2_oculii", "same")):
        print(json.dumps(evaluate(repo, S[A], S[B], f"{A[4:9]}->{B[4:9]}", lab, heads, rng, E, reg_dir, A, B, 1)), flush=True)
    for A, B in (("ntu_loop1_oculii", "ntu_loop3_oculii"), ("ntu_loop3_oculii", "ntu_loop1_oculii")):
        for sign in (1, -1):                                              # convention shown for transparency; same-direction check below fixes it
            r = evaluate(repo, S[A], S[B], f"{A[4:9]}->{B[4:9]} sign{sign:+d}", "opp", heads, rng, E, reg_dir, A, B, sign)
            print(json.dumps(r), flush=True)
    # convention check on same-direction pairs through the registration (labels trusted there)
    for A, B in (("ntu_loop2_oculii", "ntu_loop3_oculii"), ("ntu_loop3_oculii", "ntu_loop2_oculii")):
        dd = np.linalg.norm(S[A]["xy"][:S[A]["n_kf"], None] - S[B]["xy"][None, :S[B]["n_kf"]], axis=-1)
        rp = np.load(reg_dir / f"refpose_wide_{A}__{B}.npz")
        for sign in (1, -1):
            sh = []
            for q in np.flatnonzero(dd.min(1) <= 10.0)[:80]:
                cand = rp["cand"][q]
                g = np.linalg.norm(S[B]["xy"][cand.clip(max=len(S[B]["xy"]) - 1)] - S[A]["xy"][q], axis=1)
                idx = np.flatnonzero((g <= 10.0) & (cand < S[B]["n_kf"]))
                if not len(idx) or len(S[A]["cent"][q]) < 3:
                    continue
                kk = idx[np.argmin(g[idx])]; cc = int(cand[kk])
                if len(S[B]["cent"][cc]) < 3:
                    continue
                m = S[A]["cent"][q][:, :2] @ rot2(float(rp["rot_deg"][q, kk]), sign).T + rp["shift_m"][q, kk]
                sh.append(float((np.linalg.norm(m[:, None] - S[B]["cent"][cc][None, :, :2], axis=-1).min(1) <= TRUE_M).mean()))
            print(json.dumps({"registration_convention_check": f"{A[4:9]}->{B[4:9]}", "rot_sign": sign, "share_with_true_match": round(float(np.mean(sh)), 3) if sh else None, "n": len(sh)}), flush=True)


if __name__ == "__main__":
    main()
