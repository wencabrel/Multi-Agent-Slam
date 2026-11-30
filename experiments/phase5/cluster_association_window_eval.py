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


def refine(P, Q, iters=40, trim=4.0, max_shift=8.0, max_rot_deg=10.0):
    """Rigid 2-D alignment of query-window cluster positions P onto database-window positions Q (trimmed point-to-point ICP, started at the reference
    alignment).  Uses cluster positions only, never descriptors.  -> (R, t, inlier share within 3 m) or None if it fails / moves too far."""
    from scipy.spatial import cKDTree
    tree = cKDTree(Q)
    R, t = np.eye(2), np.zeros(2)
    for _ in range(iters):
        Pt = P @ R.T + t
        d, j = tree.query(Pt)
        m = d < trim
        if m.sum() < 30:
            return None
        A, B = Pt[m], Q[j[m]]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        dR = Vt.T @ U.T
        if np.linalg.det(dR) < 0:
            Vt[-1] *= -1
            dR = Vt.T @ U.T
        R, t = dR @ R, dR @ t + (cb - dR @ ca)
    if np.linalg.norm(t) > max_shift or abs(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) > max_rot_deg:
        return None
    d, _ = tree.query(P @ R.T + t)
    return R, t, float((d <= TRUE_M).mean())


def evaluate(SA, SB, label, heads, dev, rng):
    a, b = SA, SB
    dd = np.linalg.norm(a["xy"][:, None] - b["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (b["yaw"][nn] - a["yaw"])))))
    sel = np.flatnonzero((dd.min(1) <= 10.0) & ((rel < 45) if label == "same" else (rel > 135)))
    Za = {k: embed(a["feats"], h, dev) for k, h in heads.items()}
    Zb = {k: embed(b["feats"], h, dev) for k, h in heads.items()}
    ok = {k: [] for k in list(heads) + ["random"]}
    rnd_expected = []
    n_pairs = n_acc = n_acc_ctl = 0
    shifts, rots, share_real, share_ctl, share_gt = [], [], [], [], []
    for q in sel:
        iq, ib = window_clusters(a, q), window_clusters(b, nn[q])
        if len(iq) < 30 or len(ib) < 30:
            continue
        n_pairs += 1
        sub = lambda ix: rng.choice(ix, min(len(ix), 2500), replace=False)
        P, Q = a["world"][iq], b["world"][ib]
        share_gt.append(float((np.linalg.norm(P[:, None][:300] - Q[None], axis=-1).min(1) <= TRUE_M).mean()))
        fit = refine(a["world"][sub(iq)], b["world"][sub(ib)])
        # control: the same procedure against a WRONG database window 6 keyframes (60 m) further along
        wrong = window_clusters(b, min(nn[q] + 6, len(b["kf_path"]) - 1))
        ctl = refine(a["world"][sub(iq)], b["world"][sub(wrong)]) if len(wrong) >= 30 and min(nn[q] + 6, len(b["kf_path"]) - 1) != nn[q] else None
        if ctl is not None:
            n_acc_ctl += 1
            share_ctl.append(ctl[2])
        if fit is None:
            continue
        n_acc += 1
        R, t, sh = fit
        share_real.append(sh)
        shifts.append(float(np.linalg.norm(t))); rots.append(float(abs(np.degrees(np.arctan2(R[1, 0], R[0, 0])))))
        pick = rng.choice(iq, min(Q_PER_KF, len(iq)), replace=False)
        D = np.linalg.norm((a["world"][pick] @ R.T + t)[:, None] - Q[None], axis=-1)           # refined alignment
        for r in np.flatnonzero(D.min(1) <= TRUE_M):
            truth, gate = D[r] <= TRUE_M, D[r] <= GATE_M
            rnd_expected.append(truth.sum() / gate.sum())
            for k in heads:
                sc = Zb[k][ib] @ Za[k][pick[r]]
                ok[k].append(truth[np.where(gate, sc, -9).argmax()])
            ok["random"].append(truth[rng.choice(np.flatnonzero(gate))])
    n = len(rnd_expected)
    f = lambda v: round(float(np.mean(v)), 3) if len(v) else None
    return {"pair": f"{a['name']}->{b['name']} {label}", "revisit_pairs": n_pairs, "alignment_accepted": n_acc,
            "median_refinement_shift_m": round(float(np.median(shifts)), 2) if shifts else None,
            "median_refinement_rot_deg": round(float(np.median(rots)), 2) if rots else None,
            "inlier_share_real_window": f(share_real), "inlier_share_wrong_window_control": f(share_ctl),
            "accepted_control": n_acc_ctl, "reference_alignment_share": f(share_gt),
            "query_clusters": n, "random_expected": f(rnd_expected),
            "top1_gated": {k: (round(float(np.mean(v)), 3) if n else None) for k, v in ok.items()}}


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
