"""Phase 5 step 5.5 pre-test: put the learned descriptor into the prototype's cross-session harness.

Builds, for the NTU sessions of the prototype variant (ntu_loop{1,2,3}_oculii), a learned scan
descriptor per PROTOTYPE keyframe and writes cosine-distance matrices in the same format as
describe_suite.py, so desc_f15.py (same F15 verifier as the handcrafted descriptors and registration)
and quick_eval can score it.

Keyframes: recomputed exactly as build_submaps.py does (3-D path length of the prototype cache poses,
first frame at each 10 m mark) and CHECKED against the saved keyframes_gt.npz (count and positions).
Frames: the Phase 2 cache frame at the keyframe's timestamp (variant `1`), and the mean over all Phase 2
frames between the keyframe and the next one (variant `int`, ~20 frames). The timestamp match is checked.
Descriptors per frame: masked mean over clusters of (a) the frozen encoder's 256-d cluster features
(`ENC256`) and (b) the trained 128-d head output (`HEAD128`), L2-normalised.  Frames without clusters give
a zero vector (distance 1 to everything); the count is reported.

Evaluation-side file: reads keyframes_gt.npz / cache gt_xy only for the alignment check (ADR 0011 D5).

usage: PYTHONPATH=. python experiments/phase5/learned_descriptor_eval.py --repo . \
         --ckpt outputs/phase5/descriptor/run1/last.pt --out az30_rio_win150c100_lrn
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

from core.descriptors import ClusterDescriptor
from core.radar.cluster_encoder import ClusterAwareEncoder

HERE = Path(__file__).resolve().parent
SESSIONS = ("ntu_loop1_oculii", "ntu_loop2_oculii", "ntu_loop3_oculii")
BASE = "az30_rio_win150c100"


def _load_rfe(repo: Path):
    s = importlib.util.spec_from_file_location("rfe", repo / "experiments/run_front_end.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def proto_keyframes(p: np.ndarray, spacing: float = 10.0) -> np.ndarray:
    """build_submaps.py: 3-D cumulative path, first frame at each multiple of `spacing`."""
    path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    marks = np.arange(0.0, path[-1] + 1e-9, spacing)
    return np.unique(np.searchsorted(path, marks))


@torch.no_grad()
def frame_descriptors(rfe, d: dict, enc, head, dev: str, batch: int = 32):
    """-> enc256 [F, 256], head128 [F, 128] (L2-normalised masked means; zero if no cluster)."""
    nf = len(d["t"])
    e256 = np.zeros((nf, 256), np.float32)
    h128 = np.zeros((nf, 128), np.float32)
    for a in range(0, nf, batch):
        idx = np.arange(a, min(a + batch, nf))
        src = rfe.frames(d, idx, dev)
        e = enc(src, src)
        cf, mk = e.cluster_feat_src, e.cluster_mask_src.unsqueeze(-1).to(e.cluster_feat_src.dtype)
        for arr, x in ((e256, cf), (h128, head(cf))):
            s = (x * mk).sum(1) / mk.sum(1).clamp_min(1.0)
            n = s.norm(dim=-1, keepdim=True)
            arr[idx] = (s / n.clamp_min(1e-12)).cpu().numpy() * (n.cpu().numpy() > 1e-12)
    return e256, h128


def renorm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(n > 1e-12, x / np.maximum(n, 1e-12), 0.0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rfe = _load_rfe(repo)
    root = repo / "outputs/p5_snail/variants"

    enc = ClusterAwareEncoder().to(dev).eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
    head = ClusterDescriptor().to(dev).eval()
    ck = torch.load(a.ckpt, map_location=dev, weights_only=True)
    head.load_state_dict(ck["head"])

    D: dict[str, dict[str, np.ndarray]] = {}
    report = {"ckpt_epoch": ck.get("epoch")}
    for s in SESSIONS:
        traj = s.split("_")[1]                                     # loop1 / loop2 / loop3
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{traj}_oculii_ro.npz")
        kf = proto_keyframes(z["p"])
        gt = np.load(root / BASE / s / "keyframes_gt.npz")
        # ---- correctness checks of the keyframe reconstruction
        assert len(kf) == len(gt["xy"]), (s, len(kf), len(gt["xy"]))
        max_err = float(np.abs(z["gt_xy"][kf] - gt["xy"]).max())
        assert max_err < 1e-6, (s, max_err)
        # ---- frames of the Phase 2 cache
        d = rfe.load_cache(repo, traj)
        t2, tk = d["t"], z["t"][kf]
        j = np.clip(np.searchsorted(t2, tk), 1, len(t2) - 1)
        j = np.where(np.abs(t2[j - 1] - tk) < np.abs(t2[j] - tk), j - 1, j)
        dt = np.abs(t2[j] - tk)
        bounds = np.r_[tk, z["t"][-1] + 1e-3]                       # interval [t_kf[i], t_kf[i+1])
        e256, h128 = frame_descriptors(rfe, d, enc, head, dev)
        lo = np.searchsorted(t2, bounds[:-1], side="left")
        hi = np.searchsorted(t2, bounds[1:], side="left")
        nz = lambda x: np.linalg.norm(x, axis=1) > 1e-12
        out = {}
        for name, F in (("ENC256", e256), ("HEAD128", h128)):
            out[f"{name}_1"] = F[j]
            out[f"{name}_int"] = renorm(np.stack([F[l:max(h, l + 1)].mean(0) for l, h in zip(lo, hi)]))
        D[s] = out
        report[s] = dict(keyframes=len(kf), keyframes_gt_max_err_m=max_err, ts_match_max_s=round(float(dt.max()), 4),
                         ts_match_median_s=round(float(np.median(dt)), 4),
                         kf_frames_without_clusters=int((~nz(h128[j])).sum()),
                         interval_frames_median=int(np.median(hi - lo)))
    print(json.dumps(report, indent=1), flush=True)

    # ---- write distance matrices in the describe_suite format
    out_dir = root / a.out
    out_dir.mkdir(exist_ok=True)
    for s in SESSIONS:
        if not (out_dir / s).exists():
            os.symlink(root / BASE / s, out_dir / s)
    reg = root / f"{a.out}_reg"
    if not reg.exists():
        os.symlink(root / f"{BASE}_reg", reg)
    methods = list(D[SESSIONS[0]].keys())
    for q in SESSIONS:
        for dname in SESSIONS:
            np.savez_compressed(out_dir / f"dist_{q}__{dname}.npz",
                                **{m: (1.0 - D[q][m] @ D[dname][m].T).astype(np.float32) for m in methods})
    print(json.dumps({"wrote": str(out_dir), "methods": methods}), flush=True)


if __name__ == "__main__":
    main()
