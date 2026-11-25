"""Fix F4 (no ground truth): per-database-place calibration of REG scores against its own null.

Design: docs/design/p5_snail_prototype.md, "Fix F4" (pre-registered). Null for database place d:
its REG scores against the OTHER places of its own session more than NONOVERLAP keyframes away
(cannot overlap). s'(q, d) = (s(q, d) - mu_d) / sigma_d. Database-only statistics: no queries, no GT.

usage: python -I .../f4_calibrate.py --repo . --variant win150c100 --pairs q:d ...
       (needs <variant>_reg/dist_<d>__<d>.npz from f1b_register.py run on d:d)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NONOVERLAP = 5  # keyframes (10 m spacing -> > 50 m apart)


def null_stats(self_score: np.ndarray, gap: int = NONOVERLAP):
    n = self_score.shape[0]
    idx = np.arange(n)
    far = np.abs(idx[:, None] - idx[None, :]) > gap
    mu = np.array([self_score[far[:, d], d].mean() for d in range(n)])
    sd = np.array([self_score[far[:, d], d].std() for d in range(n)])
    return mu, np.maximum(sd, 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ds", HERE / "describe_suite.py")
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src, reg, dst = root / a.variant, root / f"{a.variant}_reg", root / f"{a.variant}_f4"
    dst.mkdir(exist_ok=True)
    for pr in a.pairs:
        qn, dn = pr.split(":")
        for n in (qn, dn):
            if not (dst / n).exists():
                os.symlink(src / n, dst / n)
        s = 1.0 - np.load(reg / f"dist_{qn}__{dn}.npz")["REG"]
        mu, sd = null_stats(1.0 - np.load(reg / f"dist_{dn}__{dn}.npz")["REG"])
        z = (s - mu[None]) / sd[None]
        dist = -z  # lower is better, as all distance files
        np.savez_compressed(
            dst / f"dist_{qn}__{dn}.npz",
            REG_CAL=dist,
            REG_CAL_plus_seq=np.minimum(ds.seq_filter(dist, +1), ds.seq_filter(dist, -1)),
        )
        print(json.dumps({"variant": dst.name, "pair": pr}), flush=True)


if __name__ == "__main__":
    main()
