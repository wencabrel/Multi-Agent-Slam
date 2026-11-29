"""Phase 5: cluster-level association between sessions (the use Phase 6 needs), scored with the reference.

Evaluation only (reads reference poses to build the answers; ADR 0011 D5).  For each query keyframe q of session A with a true database
keyframe d* in session B (nearest aligned reference position within 10 m, same heading class), the per-frame clusters of q and d* are carried to
the aligned reference frame with keyframes_gt.npz position/heading and the radar->livox extrinsic.  A q-cluster has a true match if a d*-cluster
lies within 2 m.  For those, the descriptor ranks all d*-clusters by cosine: top-1 accuracy, and top-1 among candidates gated to 15 m (a stand-in
for a coarse alignment).  Descriptors: trained head (HEAD128), frozen encoder (ENC256), plain geometry (GEOM: log count, std x/y/z, mean z,
mean/std rcs), random.  NOTE: sessions are compared through keyframes_gt.npz (aligned); the raw gt_odom poses of different sessions are in
different frames.  Opposite-direction pairs give no true matches at 2 m with single frames (not resolved: no overlap or alignment error).

usage: PYTHONPATH=. python experiments/phase5/cluster_association_eval.py
"""
import sys, importlib.util, json
from pathlib import Path
import numpy as np, torch

repo = Path(".").resolve(); sys.path.insert(0, str(repo))
spec = importlib.util.spec_from_file_location("lde", repo / "experiments/phase5/learned_descriptor_eval.py")
lde = importlib.util.module_from_spec(spec); spec.loader.exec_module(lde)
spec2 = importlib.util.spec_from_file_location("inv", repo / "experiments/phase5/invariance_eval.py")
inv = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(inv)
from core.descriptors import ClusterDescriptor
from core.radar.cluster_encoder import ClusterAwareEncoder
from core.pipeline.datasets.reference import read_gt_odom

dev = "cuda"; rfe = lde._load_rfe(repo)
tes = importlib.util.spec_from_file_location("te", repo / "experiments/front_end/traj_eval.py"); te = importlib.util.module_from_spec(tes); tes.loader.exec_module(te)
E = inv._livox_extrinsic(repo)
enc = ClusterAwareEncoder().to(dev).eval()
enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
head = ClusterDescriptor().to(dev).eval()
head.load_state_dict(torch.load(repo / "outputs/phase5/descriptor/run1/last.pt", map_location=dev, weights_only=True)["head"])


@torch.no_grad()
def frame_clusters(d, k):
    src = rfe.frames(d, np.array([k]), dev); e = enc(src, src)
    m = e.cluster_mask_src[0].cpu().numpy()
    f = e.cluster_feat_src[0][m]
    P = d["points"][k]; cid = d["cluster_ids"][k]; ok = ~d["is_dup"][k]
    geom = []
    for c in np.flatnonzero(m):
        p = P[(cid == c) & ok]
        geom.append([np.log1p(len(p)), *p[:, :3].std(0), p[:, 2].mean(), p[:, 4].mean(), p[:, 4].std()] if len(p) else [0] * 7)
    return dict(enc=f.cpu().numpy(), head=head(f).cpu().numpy(), cent=e.cluster_cent_src[0][m].cpu().numpy(), geom=np.array(geom, np.float32))


def world2d(cent, xy, yaw):
    p = E[:3, :3] @ cent.T + E[:3, 3:4]                       # radar -> body (livox) frame, then the aligned reference pose
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return (R @ p[:2]).T + xy


def run(A, B, label):
    sess = {s: s.split("_")[1] for s in (A, B)}
    D = {}
    for s, tr in sess.items():
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{tr}_oculii_ro.npz"); kf = lde.proto_keyframes(z["p"])
        d = rfe.load_cache(repo, tr)
        g = read_gt_odom(repo / f"data/ntu4dradlm/{tr}/gt_odom.txt"); T = te.interp_gt(g.t, g.xyz, g.quat_xyzw, d["t"])
        t2, tk = d["t"], z["t"][kf]
        j = np.clip(np.searchsorted(t2, tk), 1, len(t2) - 1); j = np.where(np.abs(t2[j - 1] - tk) < np.abs(t2[j] - tk), j - 1, j)
        gt = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
        D[s] = dict(d=d, T=T, j=j, xy=gt["xy"], yaw=gt["yaw"])
    a, b = D[A], D[B]
    dd = np.linalg.norm(a["xy"][:, None] - b["xy"][None], axis=-1); nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (b["yaw"][nn] - a["yaw"])))))
    want = np.flatnonzero((dd.min(1) <= 10.0) & ((rel < 45) if label == "same" else (rel > 135)))
    # geometry descriptor standardisation from the database session
    res = {k: [] for k in ("enc", "head", "geom", "rand")}; gated = {k: [] for k in res}; chance = []; n_q = n_c = 0
    rng = np.random.default_rng(0)
    for q in want:
        i, jj = a["j"][q], b["j"][nn[q]]
        cq, cd = frame_clusters(a["d"], i), frame_clusters(b["d"], jj)
        if not len(cq["cent"]) or not len(cd["cent"]): continue
        wq = world2d(cq["cent"], a["xy"][q], a["yaw"][q]); wd = world2d(cd["cent"], b["xy"][nn[q]], b["yaw"][nn[q]])
        dist = np.linalg.norm(wq[:, None, :] - wd[None, :, :], axis=-1)       # [nq, nd] world XY
        n_q += 1
        gm, gs = cd["geom"].mean(0), cd["geom"].std(0) + 1e-6
        feats = {"enc": (cq["enc"], cd["enc"]), "head": (cq["head"], cd["head"]),
                 "geom": ((cq["geom"] - gm) / gs, (cd["geom"] - gm) / gs), "rand": (rng.normal(size=(len(cq["enc"]), 32)), rng.normal(size=(len(cd["enc"]), 32)))}
        for c in range(len(dist)):
            if dist[c].min() > 2.0: continue
            truth = dist[c] <= 2.0; n_c += 1
            gate = dist[c] <= 15.0; chance.append(1.0 / gate.sum())
            for k, (fq, fd) in feats.items():
                x = fq[c] / (np.linalg.norm(fq[c]) + 1e-9); Y = fd / (np.linalg.norm(fd, axis=1, keepdims=True) + 1e-9)
                s = Y @ x
                res[k].append(truth[s.argmax()])
                sg = np.where(gate, s, -9); gated[k].append(truth[sg.argmax()])
    return {"pair": f"{A[4:9]}->{B[4:9]} {label}", "query_keyframes": n_q, "clusters_with_true_match": n_c,
            "top1_all_candidates": {k: round(float(np.mean(v)), 3) for k, v in res.items()},
            "top1_gated_15m": {k: round(float(np.mean(v)), 3) for k, v in gated.items()},
            "chance_gated": round(float(np.mean(chance)), 3) if chance else None}


for A, B, lab in (("ntu_loop2_oculii", "ntu_loop3_oculii", "same"), ("ntu_loop3_oculii", "ntu_loop2_oculii", "same"),
                  ("ntu_loop1_oculii", "ntu_loop3_oculii", "opp"), ("ntu_loop3_oculii", "ntu_loop1_oculii", "opp")):
    print(json.dumps(run(A, B, lab)), flush=True)
