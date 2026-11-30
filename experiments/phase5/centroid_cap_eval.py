"""Phase 5, step 5.5: how few centroids per keyframe does the descriptor-free verification (verify_bev) need?  (reference scores only)

Builds a light cache (persistent-cluster centroids, persistence, member count per keyframe + RIO poses; no descriptors), then for each cap M keeps M centroids
per keyframe either at RANDOM or the most PERSISTENT (persistence, then member count), assembles the W7 window from the capped keyframe sets and runs the
same retrieval (top-K of the fused W7 ring distance) + FFT registration as centroid_bev_eval.py.  Payload per keyframe = 360 B ring descriptor + 4 B per centroid
(fp16 x, y).

usage: PYTHONPATH=. python experiments/phase5/centroid_cap_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <dir> --pair 2 --caps 64 32 16 --k 30
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from core.descriptors.place_recognition import verify_bev
from core.radar.cluster_encoder import ClusterAwareEncoder

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("centroid_verify_eval", HERE / "centroid_verify_eval.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
cpe, lde, R2 = cv.cpe, cv.lde, cv.R2


def build_light(repo, cache):
    rfe = lde._load_rfe(repo)
    enc = ClusterAwareEncoder().to("cuda").eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location="cuda", weights_only=True)["enc"])
    for s in lde.SESSIONS:
        S = cpe.build_centered(repo, rfe, enc, {}, "cuda", s)
        off = np.cumsum([0] + [len(c) for c in S["cent"]])
        np.savez(cache / f"light_{s}.npz", cent=np.concatenate(S["cent"]), pers=np.concatenate(S["pers"]), nmem=np.concatenate(S["nmem"]), off=off, R=S["R"], p=S["p"])
        print("light cache", s, flush=True)


def capped_window(L, i, cap, mode, rng):
    """W7 window (keyframes i-15 .. i+15 step 5) in keyframe i's frame, each keyframe's set capped to `cap` centroids."""
    n = len(L["off"]) - 1
    Ri, pi = L["R"][i], L["p"][i]
    out = []
    for o in cpe.WINDOWS["W7"]:
        j = i + 5 * o
        if not 0 <= j < n:
            continue
        a, b = L["off"][j], L["off"][j + 1]
        if b == a:
            continue
        idx = np.arange(a, b)
        if cap and len(idx) > cap:
            if mode == "random":
                idx = rng.choice(idx, cap, replace=False)
            else:
                idx = idx[np.lexsort((-L["nmem"][idx], -L["pers"][idx]))[:cap]]
        w = L["cent"][idx] @ L["R"][j].T + L["p"][j]
        out.append(((w - pi) @ Ri)[:, :2])
    return np.concatenate(out) if out else np.zeros((0, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pair", type=int, required=True)
    ap.add_argument("--caps", type=int, nargs="+", required=True)
    ap.add_argument("--k", type=int, default=30)
    a = ap.parse_args()
    repo = a.repo.resolve()
    if not all((a.cache / f"light_{s}.npz").exists() for s in lde.SESSIONS):
        build_light(repo, a.cache)
    A, B = cv.PAIRS[a.pair]
    LA, LB = dict(np.load(a.cache / f"light_{A}.npz")), dict(np.load(a.cache / f"light_{B}.npz"))
    E = cpe.pae.tcd.inv._livox_extrinsic(repo)
    psiE, Et = float(np.arctan2(E[1, 0], E[0, 0])), E[:2, 3]
    g = lambda s: np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
    ga, gb = g(A), g(B)
    D = np.load(repo / "outputs/p5_snail/variants" / a.variant / f"dist_{A}__{B}.npz")["FUSED_W7"]
    dd = np.linalg.norm(ga["xy"][:, None] - gb["xy"][None], axis=-1)
    nn = dd.argmin(1)
    rel = np.abs(np.degrees(np.angle(np.exp(1j * (gb["yaw"][nn] - ga["yaw"])))))
    cls = np.where(rel < 45, "same", np.where(rel > 135, "opp", "other"))
    sel = (dd.min(1) <= 10.0) & np.isin(cls, ["same", "opp"])
    qs = np.flatnonzero(sel)
    for cap in a.caps:
        for mode in ("random", "persistent"):
            rng = np.random.default_rng(0)
            ok, err = [], []
            for q in qs:
                xq = capped_window(LA, q, cap, mode, rng)
                best = (-1.0, 0, None)
                for k in np.argsort(D[q])[: a.k]:
                    s, T = verify_bev(xq, capped_window(LB, k, cap, mode, rng))
                    if s > best[0]:
                        best = (s, k, T)
                _, k, T = best
                est = gb["xy"][k] + R2(gb["yaw"][k]) @ (R2(psiE) @ T[:2, 2] + Et)
                e = float(np.linalg.norm(est - (ga["xy"][q] + R2(ga["yaw"][q]) @ Et)))
                err.append(e)
                ok.append(e <= 10)
            print(json.dumps({"pair": f"{A[4:9]}->{B[4:9]}", "class": str(cls[qs[0]]), "n": len(qs), "k": a.k, "cap": cap, "mode": mode,
                              "bytes_per_keyframe": 360 + 4 * cap, "localised": round(float(np.mean(ok)), 3), "median_err_m": round(float(np.median(err)), 1)}), flush=True)


if __name__ == "__main__":
    main()
