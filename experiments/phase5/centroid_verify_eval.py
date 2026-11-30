"""Phase 5, step 5.5: RANSAC verification of place candidates on persistent-cluster centroids, with the learned cluster descriptors (reference scores only).

Retrieval: top-10 database keyframes by the fused W7 ring distance (FUSED_W7 of the per-session-normalised variant).  Verification: each candidate's W7
cluster set is matched to the query's by descriptor similarity (mutual nearest neighbours, per-session mean-centred descriptors, mean of the frozen-encoder
and the trained-head cosine), a rigid 2-D transform is fitted by RANSAC on the centroids (core.descriptors.place_recognition.verify) and the candidates are
re-ranked by the inlier count.  Controls: descriptors shuffled over the database clusters; geometric false-positive rate over ALL query keyframes,
including those with no revisit.  Also the payload per keyframe.

usage: PYTHONPATH=. python experiments/phase5/centroid_verify_eval.py --repo . --variant az30_rio_win150c100_ctrS
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from core.descriptors import ClusterDescriptor
from core.descriptors.place_recognition import verify_matches
from core.radar.cluster_encoder import ClusterAwareEncoder

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("centered_place_eval", HERE / "centered_place_eval.py")
cpe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpe)
lde = cpe.lde
R2 = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
TOPK = 10
PAIRS = (("ntu_loop2_oculii", "ntu_loop3_oculii"), ("ntu_loop3_oculii", "ntu_loop2_oculii"),
         ("ntu_loop1_oculii", "ntu_loop3_oculii"), ("ntu_loop3_oculii", "ntu_loop1_oculii"),
         ("ntu_loop1_oculii", "ntu_loop2_oculii"), ("ntu_loop2_oculii", "ntu_loop1_oculii"))


def build_cache(repo, cache):
    rfe = lde._load_rfe(repo)
    dev = "cuda"
    enc = ClusterAwareEncoder().to(dev).eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
    new = ClusterDescriptor().to(dev).eval()
    new.load_state_dict(torch.load(repo / "outputs/phase5/descriptor/cluster_run/best.pt", map_location=dev, weights_only=True)["head"])
    for s in lde.SESSIONS:
        S = cpe.build_centered(repo, rfe, enc, {"FROZEN": None, "NEW": new}, dev, s)
        n = len(S["cent"])
        C, F, N, off = [], [], [], [0]
        W1 = [len(c) for c in S["cent"]]
        for i in range(n):
            c, f = cpe.extended(S, i, cpe.WINDOWS["W7"], "FROZEN")
            _, g = cpe.extended(S, i, cpe.WINDOWS["W7"], "NEW")
            C.append(c); F.append(f); N.append(g); off.append(off[-1] + len(c))
        np.savez(cache / f"{s}.npz", cent=np.concatenate(C), frozen=np.concatenate(F), new=np.concatenate(N), off=np.array(off), w1=np.array(W1))
        print("cached", s, n, flush=True)


def load(cache, s):
    """cluster centroids on the CPU; the two descriptor sets per-session mean-centred (label-free), L2-normalised, as float16 on the GPU."""
    z = np.load(cache / f"{s}.npz")
    out = {"off": z["off"], "w1": z["w1"], "cent": z["cent"], "g": []}
    for k in ("frozen", "new"):
        x = torch.from_numpy(z[k]).cuda()
        x -= x.mean(0)
        x /= x.norm(dim=1, keepdim=True).clamp_min(1e-9)
        out["g"].append(x.half())
        del x
    return out


def sets(S, i):
    a, b = S["off"][i], S["off"][i + 1]
    return S["cent"][a:b, :2], S["g"][0][a:b], S["g"][1][a:b]


def gpu_matches(sim):
    """mutual nearest neighbours of a [N, M] similarity on the GPU -> [K, 2] numpy."""
    if sim.shape[0] == 0 or sim.shape[1] == 0:
        return np.zeros((0, 2), np.int64)
    a, b = sim.argmax(1), sim.argmax(0)
    q = torch.nonzero(b[a] == torch.arange(len(a), device=sim.device)).squeeze(1)
    return torch.stack([q, a[q]], 1).cpu().numpy()


def evaluate(repo, var, cache, A, B, rng):
    E = cpe.pae.tcd.inv._livox_extrinsic(repo)
    psiE, Et = float(np.arctan2(E[1, 0], E[0, 0])), E[:2, 3]
    SA, SB = load(cache, A), load(cache, B)
    ga = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{A}/keyframes_gt.npz")
    gb = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{B}/keyframes_gt.npz")
    D = np.load(var / f"dist_{A}__{B}.npz")["FUSED_W7"]
    dd = np.linalg.norm(ga["xy"][:, None] - gb["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (gb["yaw"][nn] - ga["yaw"])))))
    rev = dd.min(1) <= 10.0
    cls = np.where(rel < 45, "same", np.where(rel > 135, "opp", "other"))
    res = {m: {"inl": np.zeros(len(D)), "best": np.zeros(len(D), int), "est": np.full((len(D), 2), np.nan)} for m in ("fused", "frozen", "new", "shuffled")}
    top1 = D.argmin(1)
    for q in range(len(D)):
        cand = np.argsort(D[q])[:TOPK]
        xq, fq, nq = sets(SA, q)
        for m, r in res.items():
            sc, Ts = [], []
            for c in cand:
                xd, fd, nd = sets(SB, c)
                if m == "shuffled":
                    p = torch.from_numpy(rng.permutation(len(xd))).cuda()
                    sim = 0.5 * (fq @ fd[p].T + nq @ nd[p].T)
                else:
                    sim = {"fused": (fq @ fd.T + nq @ nd.T) / 2, "frozen": fq @ fd.T, "new": nq @ nd.T}[m]
                n_in, T = verify_matches(xq, xd, gpu_matches(sim)) if len(xq) and len(xd) else (0, np.eye(3))
                sc.append(n_in); Ts.append(T)
            sc = np.array(sc)
            k = int(np.lexsort((np.arange(len(cand)), -sc))[0])          # most inliers, ties -> better retrieval rank
            r["inl"][q], r["best"][q] = sc[k], cand[k]
            c = cand[k]                                     # position of the query's radar origin implied by the fitted transform (reference frame)
            body = R2(psiE) @ Ts[k][:2, 2] + Et
            r["est"][q] = gb["xy"][c] + R2(gb["yaw"][c]) @ body
    out = {"pair": f"{A[4:9]}->{B[4:9]}"}
    truth = ga["xy"] + np.stack([R2(y) @ Et for y in ga["yaw"]])
    err = lambda idx: np.linalg.norm(gb["xy"][idx] - ga["xy"], axis=1)
    for c in ("same", "opp"):
        sel = rev & (cls == c)
        if not sel.any():
            continue
        o = {"n": int(sel.sum()), "retrieval_top1": round(float((err(top1)[sel] <= 10).mean()), 3)}
        for m, r in res.items():
            o[f"verified_{m}"] = round(float((err(r["best"])[sel] <= 10).mean()), 3)
            e = np.linalg.norm(r["est"] - truth, axis=1)
            o[f"localised_{m}"] = round(float((e[sel] <= 10).mean()), 3)
            o[f"localisation_err_median_{m}"] = round(float(np.nanmedian(e[sel])), 1)
        out[c] = o
    # false-positive rate over ALL query keyframes (revisit or not), verified top-1 of the fused descriptors
    r = res["fused"]
    ok = np.linalg.norm(r["est"] - truth, axis=1) <= 10          # accepted = the localisation implied by the fitted transform is within 10 m
    fp = {}
    for T in (4, 6, 8, 10, 12, 15, 20):
        acc = r["inl"] >= T
        fp[T] = {"accepted": int(acc.sum()), "fp_rate": round(float((~ok[acc]).mean()), 3) if acc.any() else None,
                 "recall_over_revisits": round(float((acc & ok & rev).sum() / rev.sum()), 3)}
    out["accept_by_inliers"] = fp
    out["inliers_median_true_top1"] = float(np.median(r["inl"][rev & ok])) if (rev & ok).any() else None
    out["inliers_median_wrong_top1"] = float(np.median(r["inl"][~ok])) if (~ok).any() else None
    out["inliers_median_shuffled"] = float(np.median(res["shuffled"]["inl"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pairs", default="0,1,2,3,4,5")
    a = ap.parse_args()
    repo = a.repo.resolve()
    a.cache.mkdir(parents=True, exist_ok=True)
    if not all((a.cache / f"{s}.npz").exists() for s in lde.SESSIONS):
        build_cache(repo, a.cache)
    var = repo / "outputs/p5_snail/variants" / a.variant
    rng = np.random.default_rng(0)
    for p in a.pairs.split(","):
        A, B = PAIRS[int(p)]
        print(json.dumps(evaluate(repo, var, a.cache, A, B, rng)), flush=True)
    w1 = np.load(a.cache / "ntu_loop3_oculii.npz")["w1"]
    print(json.dumps({"payload_clusters_per_keyframe_median": float(np.median(w1)), "p90": float(np.percentile(w1, 90)),
                      "bytes_fp16_desc128_xy": int(np.median(w1) * (128 * 2 + 2 * 2)), "bytes_int8_desc128_xy_fp16": int(np.median(w1) * (128 + 4)),
                      "ring_descriptor_float32_bytes": 4 * 90}), flush=True)


if __name__ == "__main__":
    main()
