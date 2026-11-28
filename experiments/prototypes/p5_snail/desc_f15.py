"""Fair comparison: descriptor top-K fed to the same F15 verification used for registration.

Reads descriptor distance matrices (describe_suite.py output) and the SAME regpose/refpose_wide
and odometry used by the F15 registration pipeline. For each descriptor method:
  score[q, d] = -z(dist_cross[q, d])  where z uses the database's own-session null (F4-style),
                                      database place d, far indices > NONOVERLAP keyframes
  F15 = f12_scores(score, rot_deg, shift, oq, od, pool=10, w=4, step=20, local=True, anchor=wide)

Output: <variant>_desc_f15/dist_<q>__<d>.npz with one entry per method, key DESC_F15_<method>.
The verifier, odometry, step/pool/w and anchor set match the registration F15 exactly; the only
change is where the top-K candidates come from.

usage: python -I .../desc_f15.py --repo . --variant az30_rio_win150c100 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NONOVERLAP = 5  # mirrors f4_calibrate.py


def _load_verify():
    s = importlib.util.spec_from_file_location("f2v", HERE / "f2_verify.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def null_z(cross: np.ndarray, self_m: np.ndarray, gap: int = NONOVERLAP) -> np.ndarray:
    n = self_m.shape[0]
    idx = np.arange(n)
    far = np.abs(idx[:, None] - idx[None, :]) > gap
    mu = np.array([self_m[far[:, d], d].mean() for d in range(n)])
    sd = np.array([self_m[far[:, d], d].std() for d in range(n)])
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (cross - mu[None]) / sd[None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--pool", type=int, default=10)
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--step", type=int, default=20)
    a = ap.parse_args()
    f2v = _load_verify()
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src = root / a.variant
    reg = root / f"{a.variant}_reg"
    dst = root / f"{a.variant}_desc_f15"
    dst.mkdir(exist_ok=True)
    for pr in a.pairs:
        qn, dn = pr.split(":")
        for n in (qn, dn):
            if not (dst / n).exists():
                os.symlink(src / n, dst / n)
        cross = np.load(src / f"dist_{qn}__{dn}.npz")
        self_d = np.load(src / f"dist_{dn}__{dn}.npz")
        rp = np.load(reg / f"regpose_{qn}__{dn}.npz")
        oq = np.load(src / qn / "odometry.npz")
        od = np.load(src / dn / "odometry.npz")
        out = {}
        for method in cross.files:
            if method not in self_d.files:
                continue
            d = cross[method].astype(np.float64)
            z = null_z(d, self_d[method].astype(np.float64))
            score = -z  # higher = better
            f15 = f2v.f12_scores(
                score, rp["rot_deg"], rp["shift_cells"].astype(float), oq, od,
                pool=a.pool, w=a.w, step=a.step, anchor=None, local=True,
            )
            out[f"DESC_F15_{method}"] = 1.0 - f15
        np.savez_compressed(dst / f"dist_{qn}__{dn}.npz", **out)
        print(json.dumps({"variant": dst.name, "pair": pr, "methods": sorted(out)}), flush=True)


if __name__ == "__main__":
    main()
