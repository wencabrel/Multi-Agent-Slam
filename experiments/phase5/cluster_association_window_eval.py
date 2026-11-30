"""Phase 5: cluster association across sessions with a path window, same- and opposite-direction (reference scores only).

Single frames of opposite-direction passes share no clusters, so each query keyframe is compared through ALL per-frame clusters of the frames within
+-W m of path around it (W = 30), in both sessions, carried to the aligned reference frame (prototype-cache gt_xy / gt_heading per frame, radar->livox
extrinsic).  A sampled query cluster has a true match if a database-window cluster lies within 3 m (world XY).  The descriptor ranks the database-window
clusters within 15 m (a stand-in for a coarse alignment) by cosine; top-1 correct if that cluster is a true match.  Chance = 1 / (candidates within 15 m).
Descriptors: frozen encoder, first head (train_descriptor run1), new head (train_cluster_descriptor best.pt); random as a reference.
Classes: same (< 45 deg) as a control, opposite (> 135 deg) as the open question.  Pre-declared criterion for the opposite class: new head >= frozen
encoder + 0.05 (gated top-1) on both directions.

usage: PYTHONPATH=. python experiments/phase5/cluster_association_window_eval.py --repo .
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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


tcd = _mod("train_cluster_descriptor")
lde, inv = tcd.lde, tcd.inv
W_M, TRUE_M, GATE_M, Q_PER_KF = 30.0, 3.0, 15.0, 100


def load_session(repo, rfe, enc, dev, s, E):
    tr = s.split("_")[1]
    z = np.load(repo / f"outputs/p5_snail/cache/ntu_{tr}_oculii_ro.npz")
    d = rfe.load_cache(repo, tr)
    feats, cents, off = tcd.all_frame_clusters(rfe, d, enc, dev)
    t2, tp = d["t"], z["t"]
    j = np.clip(np.searchsorted(tp, t2), 0, len(tp) - 1)
    matched = np.abs(tp[j] - t2) < 1e-3
    path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(z["p"], axis=0), axis=1))])
    path2 = path[j]
    world = np.zeros((len(feats), 2))
    for k in np.flatnonzero(matched & (off[1:] > off[:-1])):
        world[off[k]:off[k + 1]] = tcd.world2d(E, cents[off[k]:off[k + 1]], z["gt_xy"][j[k]], z["gt_heading"][j[k]])
    kf = lde.proto_keyframes(z["p"])
    gt = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
    return dict(feats=feats, off=off, world=world, matched=matched, path2=path2, kf_path=path[kf], xy=gt["xy"], yaw=gt["yaw"])


def window_clusters(S, i):
    frames = np.flatnonzero(S["matched"] & (np.abs(S["path2"] - S["kf_path"][i]) <= W_M))
    idx = [np.arange(S["off"][k], S["off"][k + 1]) for k in frames]
    return np.concatenate(idx) if idx else np.zeros(0, np.int64)


@torch.no_grad()
def embed(feats, head, dev):
    x = torch.from_numpy(feats).to(dev)
    return F.normalize(head(x) if head is not None else x, dim=-1).cpu().numpy()


def evaluate(SA, SB, label, heads, dev, rng):
    a, b = SA, SB
    dd = np.linalg.norm(a["xy"][:, None] - b["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (b["yaw"][nn] - a["yaw"])))))
    sel = np.flatnonzero((dd.min(1) <= 10.0) & ((rel < 45) if label == "same" else (rel > 135)))
    Za = {k: embed(a["feats"], h, dev) for k, h in heads.items()}
    Zb = {k: embed(b["feats"], h, dev) for k, h in heads.items()}
    ok = {k: [] for k in list(heads) + ["random"]}
    chance, n_kf = [], 0
    n_sampled = n_has = n_has_shift = 0
    for q in sel:
        iq, ib = window_clusters(a, q), window_clusters(b, nn[q])
        if len(iq) < 5 or len(ib) < 5:
            continue
        pick = rng.choice(iq, min(Q_PER_KF, len(iq)), replace=False)
        D = np.linalg.norm(a["world"][pick][:, None] - b["world"][ib][None], axis=-1)       # [nq, nb]
        Dsh = np.linalg.norm(a["world"][pick][:, None] - (b["world"][ib] + np.array([40.0, 0.0]))[None], axis=-1)   # control: db shifted 40 m
        n_sampled += len(pick); n_has += int((D.min(1) <= TRUE_M).sum()); n_has_shift += int((Dsh.min(1) <= TRUE_M).sum())
        used = False
        for r in np.flatnonzero(D.min(1) <= TRUE_M):
            truth, gate = D[r] <= TRUE_M, D[r] <= GATE_M
            chance.append(truth.sum() / gate.sum())            # expected accuracy of a random pick
            used = True
            for k in heads:
                s = Zb[k][ib] @ Za[k][pick[r]]
                ok[k].append(truth[np.where(gate, s, -9).argmax()])
            ok["random"].append(truth[rng.choice(np.flatnonzero(gate))])
        n_kf += used
    n = len(chance)
    return {"pair": f"{a['name']}->{b['name']} {label}", "query_keyframes_used": n_kf, "query_clusters": n,
            "random_expected": round(float(np.mean(chance)), 3) if n else None,
            "share_of_query_clusters_with_a_true_match": round(n_has / max(n_sampled, 1), 3),
            "same_share_with_db_shifted_40m_control": round(n_has_shift / max(n_sampled, 1), 3),
            "top1_gated": {k: round(float(np.mean(v)), 3) if n else None for k, v in ok.items()}}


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
        S[s] = load_session(repo, rfe, enc, dev, s, E)
        S[s]["name"] = s.split("_")[1]
        print(json.dumps({"session": s, "clusters": int(len(S[s]["feats"])), "frames_matched_to_aligned_pose": int(S[s]["matched"].sum()), "frames": int(len(S[s]["matched"]))}), flush=True)
    rng = np.random.default_rng(0)
    for A, B, lab in (("ntu_loop2_oculii", "ntu_loop3_oculii", "same"), ("ntu_loop3_oculii", "ntu_loop2_oculii", "same"),
                      ("ntu_loop1_oculii", "ntu_loop3_oculii", "opp"), ("ntu_loop3_oculii", "ntu_loop1_oculii", "opp")):
        print(json.dumps(evaluate(S[A], S[B], lab, heads, dev, rng)), flush=True)


if __name__ == "__main__":
    main()
