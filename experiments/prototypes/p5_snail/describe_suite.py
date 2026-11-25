"""Stage 2 (NO POSES): baseline descriptors + retrieval for the caveat-closure protocol.

Design: docs/design/p5_snail_prototype.md (ADR 0010). Reads only submaps.npz of a variant.
Methods (all on identical submaps):
  SC_G, SC_GP  Scan Context (max height; + mean normalised strength), full yaw search
  CC           CartContext (Hilger et al. 2025): 30x30 m, 20x20 cells, sum(raw strength)/1000,
               empty -1, cosine; opposite-viewpoint query = double-flipped descriptor
  RING         RING++ math from official MR_SLAM util.py (generate_RING occupancy BEV 120x120,
               Radon over linspace(0, 2pi, 120), forward_row_fft |FFT| along detector,
               fast_corr_RINGplusplus); Radon via skimage
  *+seq        sequence filter (Hilger Eq. 7, w = 6): mean along diagonal (same viewpoint)
               and anti-diagonal (opposite viewpoint); score = min of both
Runs on GPU (torch) in the super4d env.

usage: python -I .../describe_suite.py --repo . --variant main --pairs snail_S_oculii:snail_D_oculii ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from skimage.transform import radon

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SC_RINGS, SC_SECTORS, SC_ZOFF = 20, 60, 3.0
CC_SIDE, CC_CELLS, CC_DIV = 30.0, 20, 1000.0
RING_N = 120
SEQ_W = 6


def load(path: Path):
    # Read each array ONCE: NpzFile[k] re-reads the whole array on every access, and slices of
    # those fresh copies would keep one full copy alive per submap (OOM on 31 GB at ~500 submaps).
    with np.load(path, allow_pickle=False) as z:
        arr = {k: z[k] for k in ("xyz", "zmax", "raw_sum", "norm_mean", "offsets")}
    off = arr["offsets"]
    return [
        {k: arr[k][off[i] : off[i + 1]] for k in ("xyz", "zmax", "raw_sum", "norm_mean")}
        for i in range(len(off) - 1)
    ]


# ----------------------------------------------------------------------------- Scan Context
def sc_desc(s, rmax):
    xyz = s["xyz"]
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    th = np.mod(np.arctan2(xyz[:, 1], xyz[:, 0]), 2 * np.pi)
    ok = r < rmax
    ri = np.minimum((r[ok] / rmax * SC_RINGS).astype(int), SC_RINGS - 1)
    si = np.minimum((th[ok] / (2 * np.pi) * SC_SECTORS).astype(int), SC_SECTORS - 1)
    flat = ri * SC_SECTORS + si
    G = np.zeros(SC_RINGS * SC_SECTORS)
    np.maximum.at(G, flat, np.clip(s["zmax"][ok] + SC_ZOFF, 0.0, None))
    cnt = np.bincount(flat, minlength=G.size)
    P = np.bincount(flat, weights=s["norm_mean"][ok], minlength=G.size) / np.maximum(cnt, 1)
    occ = (cnt > 0).reshape(SC_RINGS, SC_SECTORS).any(0)
    return G.reshape(SC_RINGS, SC_SECTORS), P.reshape(SC_RINGS, SC_SECTORS), occ


def sc_matrix(Q, Qocc, D, Docc):
    """Q [Nq, K, S], D [Nd, K, S], occ [., S] -> min over shifts of (1 - mean column cosine)."""
    Q, D = torch.tensor(Q, device=DEV, dtype=torch.float32), torch.tensor(
        D, device=DEV, dtype=torch.float32
    )
    Qo, Do = torch.tensor(Qocc, device=DEV), torch.tensor(Docc, device=DEV)
    Dn = D.norm(dim=1)
    best = torch.full((Q.shape[0], D.shape[0]), float("inf"), device=DEV)
    for s in range(Q.shape[-1]):
        q = torch.roll(Q, s, dims=-1)
        qo = torch.roll(Qo, s, dims=-1)
        qn = q.norm(dim=1)
        dot = torch.einsum("qks,dks->qds", q, D)
        both = qo[:, None, :] & Do[None] & (qn[:, None, :] > 0) & (Dn[None] > 0)
        cos = torch.where(
            both, dot / (qn[:, None, :] * Dn[None]).clamp_min(1e-12), torch.zeros_like(dot)
        )
        m = both.sum(-1)
        d = torch.where(
            m > 0, 1 - cos.sum(-1) / m.clamp_min(1), torch.ones_like(m, dtype=torch.float32)
        )
        best = torch.minimum(best, d)
    return best.cpu().numpy()


# ----------------------------------------------------------------------------- CartContext
def cc_desc(s):
    xyz, raw = s["xyz"], s["raw_sum"]
    h = CC_SIDE / 2
    ok = (np.abs(xyz[:, 0]) < h) & (np.abs(xyz[:, 1]) < h)
    i = ((xyz[ok, 0] + h) / CC_SIDE * CC_CELLS).astype(int).clip(0, CC_CELLS - 1)
    j = ((xyz[ok, 1] + h) / CC_SIDE * CC_CELLS).astype(int).clip(0, CC_CELLS - 1)
    img = np.zeros((CC_CELLS, CC_CELLS))
    np.add.at(img, (i, j), raw[ok])
    occ = np.zeros_like(img, bool)
    occ[i, j] = True
    img = img / CC_DIV
    img[~occ] = -1.0
    return img


def cosine_dist(Q, D):
    Q = torch.tensor(Q.reshape(len(Q), -1), device=DEV, dtype=torch.float32)
    D = torch.tensor(D.reshape(len(D), -1), device=DEV, dtype=torch.float32)
    Q = Q / Q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    D = D / D.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (1 - Q @ D.T).cpu().numpy()


# ----------------------------------------------------------------------------- RING (RING++ math)
def ring_desc(s, rmax):
    xyz = s["xyz"]
    ok = (np.abs(xyz[:, 0]) < rmax) & (np.abs(xyz[:, 1]) < rmax)
    i = ((xyz[ok, 0] + rmax) / (2 * rmax) * RING_N).astype(int).clip(0, RING_N - 1)
    j = ((xyz[ok, 1] + rmax) / (2 * rmax) * RING_N).astype(int).clip(0, RING_N - 1)
    bev = np.zeros((RING_N, RING_N))
    bev[i, j] = 1.0
    theta = np.degrees(np.linspace(0, 2 * np.pi, RING_N))  # official: linspace(0, 2pi, num_ring)
    sino = radon(bev, theta=theta, circle=True).T  # [angles, detector] like torch-radon
    return np.abs(np.fft.fft(sino, axis=-1, norm="ortho"))  # forward_row_fft


def ring_matrix(Q, D):
    """fast_corr_RINGplusplus: per-descriptor normalisation, circular correlation over angle."""

    def prep(X):
        X = torch.tensor(np.asarray(X), device=DEV, dtype=torch.float32)
        m = X.mean(dim=(1, 2), keepdim=True)
        sd = X.std(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        return torch.fft.fft((X - m) / sd, dim=1, norm="ortho")

    Qf, Df = prep(Q), prep(D)
    out = np.zeros((len(Q), len(D)), np.float32)
    for a in range(0, len(Q), 8):
        corr = torch.fft.ifft(Qf[a : a + 8, None] * Df[None].conj(), dim=2, norm="ortho").abs()
        corr = corr.sum(dim=-1)  # sum over detector -> [b, Nd, angles]
        mx = corr.max(dim=-1).values
        out[a : a + 8] = (1 - mx / (0.15 * RING_N * RING_N)).cpu().numpy()
    return out


# ----------------------------------------------------------------------------- sequences
def seq_filter(D: np.ndarray, sign: int, w: int = SEQ_W) -> np.ndarray:
    """mean_{i<w} D[q-i, c-i] (sign=+1, same viewpoint) or D[q-i, c+i] (sign=-1, opposite)."""
    nq, nd = D.shape
    acc = np.zeros_like(D, dtype=np.float64)
    cnt = np.zeros_like(D, dtype=np.float64)
    for i in range(w):
        qs = slice(i, nq)
        src_q = slice(0, nq - i)
        if sign > 0:
            cd, cs = slice(i, nd), slice(0, nd - i)
        else:
            cd, cs = slice(0, nd - i), slice(i, nd)
        acc[qs, cd] += D[src_q, cs]
        cnt[qs, cd] += 1
    return acc / np.maximum(cnt, 1)


def run_pair(vdir: Path, qname: str, dname: str, crop: float):
    Qs, Ds = load(vdir / qname / "submaps.npz"), load(vdir / dname / "submaps.npz")
    res = {}
    sq = [sc_desc(s, crop) for s in Qs]
    sd = [sc_desc(s, crop) for s in Ds]
    Qo, Do = np.array([x[2] for x in sq]), np.array([x[2] for x in sd])
    res["SC_G"] = (
        sc_matrix(np.array([x[0] for x in sq]), Qo, np.array([x[0] for x in sd]), Do),
    ) * 2
    qgp = np.concatenate([np.array([x[0] for x in sq]), np.array([x[1] for x in sq])], axis=1)
    dgp = np.concatenate([np.array([x[0] for x in sd]), np.array([x[1] for x in sd])], axis=1)
    res["SC_GP"] = (sc_matrix(qgp, Qo, dgp, Do),) * 2
    cq, cd = np.array([cc_desc(s) for s in Qs]), np.array([cc_desc(s) for s in Ds])
    res["CC"] = (cosine_dist(cq, cd), cosine_dist(cq[:, ::-1, ::-1].copy(), cd))  # (sv, ov)
    res["RING"] = (
        ring_matrix([ring_desc(s, crop) for s in Qs], [ring_desc(s, crop) for s in Ds]),
    ) * 2
    out = {}
    for m, (dsv, dov) in res.items():
        out[m] = np.minimum(dsv, dov)
        out[m + "+seq"] = np.minimum(seq_filter(dsv, +1), seq_filter(dov, -1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--crop", type=float, default=50.0)
    ap.add_argument("--pairs", nargs="+", required=True, help="query:database session names")
    a = ap.parse_args()
    vdir = a.repo.resolve() / "outputs/p5_snail/variants" / a.variant
    for pr in a.pairs:
        qn, dn = pr.split(":")
        D = run_pair(vdir, qn, dn, a.crop)
        np.savez_compressed(
            vdir / f"dist_{qn}__{dn}.npz", **{k.replace("+", "_plus_"): v for k, v in D.items()}
        )
        print(
            json.dumps(
                {
                    "variant": a.variant,
                    "pair": pr,
                    "methods": sorted(D),
                    "shape": list(next(iter(D.values())).shape),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
