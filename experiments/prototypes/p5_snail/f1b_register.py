"""Fix F1b (NO POSES): explicit geometric registration score between place submaps.

Design: docs/design/p5_snail_prototype.md, "Fix attempt F1b" (pre-registered). Geometry only:
binary BEV occupancy, 1 m cells over +-50 m. For each query, 72 exact point rotations (5 deg),
all translations within +-20 m via zero-padded FFT cross-correlation (no wrap-around);
score = max overlap / sqrt(|Q| |D|); distance = 1 - score. Writes the same distance-file format
as describe_suite (methods REG, REG+seq) into variant "<variant>_reg", whose session folders are
symlinks to the source variant, so evaluate_suite scores it unchanged.

usage: python -I .../f1b_register.py --repo . --variant win100 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CELL, MAXSHIFT, NROT = 1.0, 20, 72
HALF = float(os.environ.get("F1_REG_HALF", "50"))  # F1b: 50 m; F1c: 100 m (pre-registered)
PAD = 128 if HALF <= 50 else 256
NG = int(2 * HALF / CELL)  # 100 cells
assert PAD >= NG + MAXSHIFT  # circular correlation is exact for |shift| <= MAXSHIFT


def _suite():
    spec = importlib.util.spec_from_file_location("describe_suite", HERE / "describe_suite.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def raster(xy: np.ndarray) -> np.ndarray:
    ij = np.floor((xy + HALF) / CELL).astype(int)
    ok = (ij >= 0).all(1) & (ij < NG).all(1)
    img = np.zeros((PAD, PAD), np.float32)
    img[ij[ok, 0], ij[ok, 1]] = 1.0
    return img


def rotations(xy: np.ndarray) -> np.ndarray:
    th = np.radians(np.arange(NROT) * 360.0 / NROT)
    c, s = np.cos(th), np.sin(th)
    return np.stack(
        [
            raster(np.c_[c[k] * xy[:, 0] - s[k] * xy[:, 1], s[k] * xy[:, 0] + c[k] * xy[:, 1]])
            for k in range(NROT)
        ]
    )


def shift_mask() -> torch.Tensor:
    idx = np.r_[0 : MAXSHIFT + 1, PAD - MAXSHIFT : PAD]
    m = torch.zeros(PAD, PAD, dtype=torch.bool)
    m[np.ix_(idx, idx)] = True
    return m.to(DEV)


def score_matrix(Qxy: list, Dxy: list, chunk: int = 24):
    """-> (dist [Nq, Nd], best_rot_deg [Nq, Nd], best_shift_cells [Nq, Nd, 2])."""
    D = torch.tensor(np.stack([raster(x) for x in Dxy]), device=DEV)
    nD = D.sum(dim=(1, 2)).clamp_min(1)
    Df = torch.fft.rfft2(D)
    mask = shift_mask()
    dist = np.ones((len(Qxy), len(Dxy)), np.float32)
    brot = np.zeros((len(Qxy), len(Dxy)), np.float32)
    bsh = np.zeros((len(Qxy), len(Dxy), 2), np.int16)
    for i, q in enumerate(Qxy):
        Q = torch.tensor(rotations(q), device=DEV)  # [R, P, P]
        nQ = Q[0].sum().clamp_min(1)
        Qf = torch.fft.rfft2(Q)
        for a in range(0, len(Dxy), chunk):
            # corr[r, d, s] = sum_p Q_r(p) D_d(p + s)  ->  irfft2(conj(Qf) * Df)
            c = torch.fft.irfft2(Qf.conj()[:, None] * Df[None, a : a + chunk], s=(PAD, PAD))
            c = c.masked_fill(~mask, -1.0)
            flat = c.flatten(2).max(dim=2)  # over shifts
            best, r = flat.values.max(dim=0)  # over rotations
            s = flat.indices.gather(0, r[None]).squeeze(0)
            sc = best / torch.sqrt(nQ * nD[a : a + chunk])
            dist[i, a : a + chunk] = (1 - sc).cpu().numpy()
            brot[i, a : a + chunk] = (r * 360.0 / NROT).cpu().numpy()
            sx, sy = (s // PAD).cpu().numpy(), (s % PAD).cpu().numpy()
            bsh[i, a : a + chunk, 0] = np.where(sx > PAD // 2, sx - PAD, sx)
            bsh[i, a : a + chunk, 1] = np.where(sy > PAD // 2, sy - PAD, sy)
    return dist, brot, bsh


def disc_mask() -> np.ndarray:
    """Footprint of every raster: cells whose centres lie within HALF of the origin."""
    c = (np.arange(PAD) + 0.5) * CELL - HALF
    m = (c[:, None] ** 2 + c[None, :] ** 2) <= HALF**2
    m[NG:, :] = False
    m[:, NG:] = False
    return m.astype(np.float32)


def score_matrix_ncc(Qxy: list, Dxy: list, chunk: int = 24):
    """F3: masked zero-mean NCC (Padfield, IEEE TIP 2012) over the overlapping footprint, for every
    rotation and every shift within +-MAXSHIFT. Binary maps: S_qq = S_q, S_dd = S_d.
    -> (dist [Nq, Nd], best_rot_deg, best_shift_cells)."""
    M = torch.tensor(disc_mask(), device=DEV)
    Mf = torch.fft.rfft2(M)
    corr = lambda Af, Bf: torch.fft.irfft2(Af.conj() * Bf, s=(PAD, PAD))  # noqa: E731
    N = corr(Mf, Mf).clamp_min(1.0)  # overlap count per shift
    D = torch.tensor(np.stack([raster(x) for x in Dxy]), device=DEV) * M
    Df = torch.fft.rfft2(D)
    Sd = corr(Mf[None], Df)  # [Nd, P, P]
    mask = shift_mask()
    dist = np.ones((len(Qxy), len(Dxy)), np.float32)
    brot = np.zeros((len(Qxy), len(Dxy)), np.float32)
    bsh = np.zeros((len(Qxy), len(Dxy), 2), np.int16)
    for i, q in enumerate(Qxy):
        Q = torch.tensor(rotations(q), device=DEV) * M
        Qf = torch.fft.rfft2(Q)
        Sq = corr(Qf, Mf[None])  # [R, P, P]
        varq = (Sq - Sq**2 / N).clamp_min(0)
        for a in range(0, len(Dxy), chunk):
            Sqd = corr(Qf[:, None], Df[None, a : a + chunk])  # [R, c, P, P]
            sd = Sd[None, a : a + chunk]
            num = Sqd - Sq[:, None] * sd / N
            den = torch.sqrt(varq[:, None] * (sd - sd**2 / N).clamp_min(0))
            ncc = torch.where(den > 1e-6, num / den.clamp_min(1e-6), torch.zeros_like(num))
            ncc = ncc.masked_fill(~mask, -1.0)
            flat = ncc.flatten(2).max(dim=2)
            best, r = flat.values.max(dim=0)
            s = flat.indices.gather(0, r[None]).squeeze(0)
            dist[i, a : a + chunk] = (1 - best).cpu().numpy()
            brot[i, a : a + chunk] = (r * 360.0 / NROT).cpu().numpy()
            sx, sy = (s // PAD).cpu().numpy(), (s % PAD).cpu().numpy()
            bsh[i, a : a + chunk, 0] = np.where(sx > PAD // 2, sx - PAD, sx)
            bsh[i, a : a + chunk, 1] = np.where(sy > PAD // 2, sy - PAD, sy)
    return dist, brot, bsh


def crop_shift(Q: list, D: list, r: float, brot: np.ndarray, chunk: int = 24) -> np.ndarray:
    """Shift of every pair at its full-map rotation brot, from the points within r m of each submap
    origin. Rotation stays full-map: a 25 m patch has too little lever arm (R->D rotation error
    1.7 -> 8.3 deg when the crop also picks the rotation). Raster over +-r only (~4x cheaper)."""
    global HALF, NG, PAD
    keep = lambda x: x[np.hypot(x[:, 0], x[:, 1]) <= r]  # noqa: E731
    saved = HALF, NG, PAD
    HALF = float(r)
    NG = int(2 * HALF / CELL)
    PAD = 1 << int(np.ceil(np.log2(NG + MAXSHIFT)))
    try:
        Df = torch.fft.rfft2(torch.tensor(np.stack([raster(keep(x)) for x in D]), device=DEV))
        mask = shift_mask()
        ridx = torch.tensor(np.rint(brot * NROT / 360.0).astype(np.int64) % NROT, device=DEV)
        bsh = np.zeros((len(Q), len(D), 2), np.int16)
        for i, q in enumerate(Q):
            Qf = torch.fft.rfft2(torch.tensor(rotations(keep(q)), device=DEV))
            for a in range(0, len(D), chunk):
                n = min(chunk, len(D) - a)
                qf = Qf[ridx[i, a : a + n]]  # [n, P, P/2+1]: each pair at its own rotation
                c = torch.fft.irfft2(qf.conj() * Df[a : a + n], s=(PAD, PAD))
                s = c.masked_fill(~mask, -1.0).flatten(1).argmax(dim=1)
                sx, sy = (s // PAD).cpu().numpy(), (s % PAD).cpu().numpy()
                bsh[i, a : a + n, 0] = np.where(sx > PAD // 2, sx - PAD, sx)
                bsh[i, a : a + n, 1] = np.where(sy > PAD // 2, sy - PAD, sy)
        return bsh
    finally:
        HALF, NG, PAD = saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--score", choices=("cosine", "ncc"), default="cosine")
    ap.add_argument("--pose-crop", type=float, default=None, help="also write regpose_crop<R>: shift from points within R m")
    a = ap.parse_args()
    ds = _suite()
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src = root / a.variant
    dst = root / (f"{a.variant}_reg" if a.score == "cosine" else f"{a.variant}_regz")
    dst.mkdir(exist_ok=True)
    for pr in a.pairs:
        qn, dn = pr.split(":")
        for n in (qn, dn):
            if not (dst / n).exists():
                os.symlink(src / n, dst / n)
        Q = [s["xyz"][:, :2].astype(float) for s in ds.load(src / qn / "submaps.npz")]
        D = [s["xyz"][:, :2].astype(float) for s in ds.load(src / dn / "submaps.npz")]
        fn, tag = (score_matrix, "REG") if a.score == "cosine" else (score_matrix_ncc, "REGZ")
        dist, brot, bsh = fn(Q, D)
        if a.pose_crop:
            # The far ends of a +-100 m submap carry its odometry drift and pull the peak ~12 m off
            # the truth (S->D misses: 6% of true-pair shifts within 5 m of GT, 83% from the central
            # 25 m). Written beside the full-map pose, not over it: F15's verification needs the
            # full-map shifts (0.957 -> 0.877 on S->D with cropped ones); F16 localisation uses these.
            np.savez_compressed(
                dst / f"regpose_crop{int(a.pose_crop)}_{qn}__{dn}.npz",
                rot_deg=brot, shift_cells=crop_shift(Q, D, a.pose_crop, brot),
            )
        out = {
            tag: dist,
            f"{tag}_plus_seq": np.minimum(ds.seq_filter(dist, +1), ds.seq_filter(dist, -1)),
        }
        np.savez_compressed(dst / f"dist_{qn}__{dn}.npz", **out)
        np.savez_compressed(dst / f"regpose_{qn}__{dn}.npz", rot_deg=brot, shift_cells=bsh)
        print(json.dumps({"variant": dst.name, "pair": pr, "shape": list(dist.shape)}), flush=True)


if __name__ == "__main__":
    main()
