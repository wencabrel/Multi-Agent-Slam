"""F13 (pre-registered, Limit 2): sequence alignment of the query session against the database.

Measured cause (docs/design/p5_snail_prototype.md, F12c): after six weeks the true alignment loses to
aliased ones on single-place evidence, and long rigid predictions (300-600 m) accumulate odometry
drift. Sequence alignment (SeqSLAM, Milford & Wyeth ICRA 2012; graph search, Vysotska & Stachniss
RA-L 2016) links only CONSECUTIVE keyframes, so it is drift-immune, and it integrates many weak
per-place scores. Offline max-product (Viterbi) with per-query max-marginals.

States per query q: (database keyframe j, direction +-1) and one LOST state.
  emission  z[q, j] = calibrated score (-REG_CAL, F4) if the registered relative heading agrees with
            the direction (|rot| <= 45 deg for +1, |rot - 180| <= 45 deg for -1), else Z_LOST
  chain     (j - d*D, d) -> (j, d), D in {0, 1, 2}; D = 1 free, 0 / 2 cost STEP_COST (keyframes are
            10 m apart in both sessions)
  LOST      emission Z_LOST; entering a chain costs ENTER_COST; leaving a chain is free
Output: score[q, j] = max over d of max-marginal (forward + backward - emission); written as
REG_F13 = -score into <variant>_f13.

usage: python -I .../f13_sequence.py --repo . --variant ro_win150c100 --pairs q:d ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

Z_LOST, ENTER_COST, STEP_COST, GATE_DEG = 1.0, 3.0, 0.5, 45.0
STEPS = ((0, STEP_COST), (1, 0.0), (2, STEP_COST))


def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def emissions(z: np.ndarray, rot_deg: np.ndarray) -> np.ndarray:
    """-> E [Nq, 2, Nd]: direction index 0 = +1 (same), 1 = -1 (opposite)."""
    same = np.abs(_wrap_deg(rot_deg)) <= GATE_DEG
    opp = np.abs(_wrap_deg(rot_deg - 180.0)) <= GATE_DEG
    return np.stack([np.where(same, z, Z_LOST), np.where(opp, z, Z_LOST)], axis=1)


def _shift(v: np.ndarray, k: int) -> np.ndarray:
    """out[j] = v[j - k] (-inf outside)."""
    out = np.full_like(v, -np.inf)
    if k >= 0:
        out[k:] = v[: len(v) - k] if k else v
    else:
        out[:k] = v[-k:]
    return out


def _chain_step(prev: np.ndarray, forward: bool) -> np.ndarray:
    """prev [2, Nd] -> best incoming value per (d, j) from the chain predecessors (forward) or the
    best outgoing value per (d, j) over chain successors (backward)."""
    out = np.full_like(prev, -np.inf)
    for di, d in enumerate((1, -1)):
        for k, cost in STEPS:
            s = d * k if forward else -d * k
            out[di] = np.maximum(out[di], _shift(prev[di], s) - cost)
    return out


def marginals(z: np.ndarray, rot_deg: np.ndarray):
    """-> (chain max-marginals [Nq, 2, Nd], LOST max-marginals [Nq])."""
    E = emissions(z, rot_deg)
    nq = len(z)
    Fc = np.empty_like(E)
    Fl = np.empty(nq)
    Fc[0], Fl[0] = E[0] - ENTER_COST, Z_LOST
    for q in range(1, nq):
        Fc[q] = E[q] + np.maximum(_chain_step(Fc[q - 1], True), Fl[q - 1] - ENTER_COST)
        Fl[q] = Z_LOST + max(Fl[q - 1], Fc[q - 1].max())
    Bc = np.zeros_like(E)
    Bl = np.zeros(nq)
    for q in range(nq - 2, -1, -1):
        nxt = E[q + 1] + Bc[q + 1]  # value of entering each chain state at q + 1
        nl = Z_LOST + Bl[q + 1]
        Bc[q] = np.maximum(_chain_step(nxt, False), nl)
        Bl[q] = max(nl, nxt.max() - ENTER_COST)
    return Fc + Bc, Fl + Bl


def sequence_scores(z: np.ndarray, rot_deg: np.ndarray) -> np.ndarray:
    """z [Nq, Nd] calibrated scores, rot_deg [Nq, Nd] registered rotations -> max-marginal [Nq, Nd]."""
    return marginals(z, rot_deg)[0].max(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    a = ap.parse_args()
    root = a.repo.resolve() / "outputs/p5_snail/variants"
    src, reg, dst = root / a.variant, root / f"{a.variant}_reg", root / f"{a.variant}_f13"
    dst.mkdir(exist_ok=True)
    for pr in a.pairs:
        qn, dn = pr.split(":")
        for n in (qn, dn):
            if not (dst / n).exists():
                os.symlink(src / n, dst / n)
        z = -np.load(root / f"{a.variant}_f4" / f"dist_{qn}__{dn}.npz")["REG_CAL"]
        rot = np.load(reg / f"regpose_{qn}__{dn}.npz")["rot_deg"]
        np.savez_compressed(dst / f"dist_{qn}__{dn}.npz", REG_F13=-sequence_scores(z, rot))
        print(json.dumps({"variant": dst.name, "pair": pr}), flush=True)


if __name__ == "__main__":
    main()
