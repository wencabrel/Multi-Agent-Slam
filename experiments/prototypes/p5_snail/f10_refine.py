"""F10 (pre-registered, Limit 1 step 4): sub-degree refinement of the ANCHOR registrations.

Measured cause (step 1): F6/F9 position predictions miss by the anchor-rotation lever arm; the F1c
registration grid is 5 deg / 1 m. For every query q and each of its top-K candidates c (same
ranking f2_verify uses: F4 calibrated score), re-run the same binary-BEV FFT correlation on a finer
grid: rotations rot0 + [-3, 3] deg in 0.25 deg steps, 0.5 m cells, shifts within +-20 m.
Geometry only (no poses). Writes <variant>_reg/refpose_<q>__<d>.npz: cand [Nq, K] (database index),
rot_deg [Nq, K], shift_m [Nq, K, 2] with the f1b convention x_c = R(rot) x_q + shift.

usage: python -I .../f10_refine.py --repo . --variant ro_win150c100 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CELL, HALF, MAXSHIFT_M, TOPK = 0.5, 100.0, 20.0, 20
DTH = np.arange(-3.0, 3.0 + 1e-9, 0.25)
# F14 (--wide): opposite-direction score peaks sit 10-50 m along track from the query, beyond the
# +-20 m search, so the anchor shift saturates; widen shift to +-50 m and rotation to +-10 deg.
WIDE_SHIFT_M, WIDE_DTH = 50.0, np.arange(-10.0, 10.0 + 1e-9, 0.25)
NG = int(2 * HALF / CELL)
MS = int(MAXSHIFT_M / CELL)
PAD = 512
assert PAD >= NG + int(WIDE_SHIFT_M / CELL)  # circular correlation exact for both windows


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def raster_rot(xy: torch.Tensor, th_deg: torch.Tensor) -> torch.Tensor:
    """xy [n, 2], th_deg [R] -> binary rasters [R, PAD, PAD] of R(th) xy."""
    th = torch.deg2rad(th_deg)[:, None]
    c, s = torch.cos(th), torch.sin(th)
    x = c * xy[None, :, 0] - s * xy[None, :, 1]
    y = s * xy[None, :, 0] + c * xy[None, :, 1]
    i = torch.floor((x + HALF) / CELL).long()
    j = torch.floor((y + HALF) / CELL).long()
    ok = (i >= 0) & (i < NG) & (j >= 0) & (j < NG)
    r = torch.arange(len(th_deg), device=xy.device)[:, None].expand_as(i)
    img = torch.zeros(len(th_deg), PAD, PAD, device=xy.device)
    img[r[ok], i[ok], j[ok]] = 1.0
    return img


def shift_mask(ms: int = MS) -> torch.Tensor:
    idx = np.r_[0 : ms + 1, PAD - ms : PAD]
    m = torch.zeros(PAD, PAD, dtype=torch.bool)
    m[np.ix_(idx, idx)] = True
    return m.to(DEV)


def refine_pairs(Qxy, Dxy, pairs, rot0, wide=False):
    """pairs [M, 2] (q, d) indices; rot0 [Nq, Nd] coarse rotation (deg). -> rot [M], shift_m [M, 2].
    Pairs are processed grouped by q so each query raster set is built once per candidate."""
    mask = shift_mask(int(WIDE_SHIFT_M / CELL) if wide else MS)
    dth = torch.tensor(WIDE_DTH if wide else DTH, device=DEV, dtype=torch.float32)
    rot = np.zeros(len(pairs), np.float32)
    sh = np.zeros((len(pairs), 2), np.float32)
    Dcache, xq_q, xq = {}, None, None
    for m in np.lexsort((pairs[:, 1], pairs[:, 0])):
        q, c = int(pairs[m, 0]), int(pairs[m, 1])
        if q != xq_q:
            xq_q, xq = q, torch.tensor(Qxy[q], device=DEV, dtype=torch.float32)
        if c not in Dcache:
            if len(Dcache) > 1500:
                Dcache.clear()
            xd = torch.tensor(Dxy[c], device=DEV, dtype=torch.float32)
            Dcache[c] = torch.fft.rfft2(raster_rot(xd, torch.zeros(1, device=DEV)))[0]
        ths = float(rot0[q, c]) + dth
        Qf = torch.fft.rfft2(raster_rot(xq, ths))
        corr = torch.fft.irfft2(Qf.conj() * Dcache[c][None], s=(PAD, PAD)).masked_fill(~mask, -1.0)
        flat = corr.flatten(1).max(dim=1)
        r = int(flat.values.argmax())
        s = int(flat.indices[r])
        sx, sy = s // PAD, s % PAD
        sx, sy = (sx - PAD if sx > PAD // 2 else sx), (sy - PAD if sy > PAD // 2 else sy)
        rot[m] = float(ths[r]) % 360.0
        sh[m] = (sx * CELL, sy * CELL)
    return rot, sh


def refine(Qxy, Dxy, cand, rot0, wide=False):
    """cand [Nq, K] db indices -> rot [Nq, K], shift_m [Nq, K, 2] (anchor refinement, F10/F14)."""
    nq, k = cand.shape
    pairs = np.c_[np.repeat(np.arange(nq), k), cand.ravel()]
    rot, sh = refine_pairs(Qxy, Dxy, pairs, rot0, wide)
    return rot.reshape(nq, k), sh.reshape(nq, k, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--wide", action="store_true", help="F14: +-50 m shift, +-10 deg rotation")
    a = ap.parse_args()
    ds = _load("describe_suite")
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src, reg = root / a.variant, root / f"{a.variant}_reg"
    for pr in a.pairs:
        qn, dn = pr.split(":")
        score = -np.load(root / f"{a.variant}_f4" / f"dist_{qn}__{dn}.npz")["REG_CAL"]
        cand = np.argsort(-score, axis=1)[:, :TOPK]  # identical to f2_verify's candidate set
        rot0 = np.load(reg / f"regpose_{qn}__{dn}.npz")["rot_deg"]
        Q = [s["xyz"][:, :2].astype(np.float32) for s in ds.load(src / qn / "submaps.npz")]
        D = [s["xyz"][:, :2].astype(np.float32) for s in ds.load(src / dn / "submaps.npz")]
        rot, sh = refine(Q, D, cand, rot0, a.wide)
        tag = "refpose_wide" if a.wide else "refpose"
        np.savez_compressed(reg / f"{tag}_{qn}__{dn}.npz", cand=cand, rot_deg=rot, shift_m=sh)
        print(json.dumps({"pair": pr, "queries": len(Q)}), flush=True)


if __name__ == "__main__":
    main()
