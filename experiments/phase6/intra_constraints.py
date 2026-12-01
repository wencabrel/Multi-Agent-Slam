"""Phase 6: within-session revisit edges (loop closures) of one session, the same verifier and features as the cross-session edges.

Candidates = the 30 best ring-distance keyframes of the SAME session at least MIN_GAP keyframes away (a neighbour in time would match trivially); verify_bev + refine_transform;
the best candidate of every query with its correlation contrast and agreement (payload_compare.constraints).  Cross-session edges cannot see a bias common to all sessions
(a scale or heading error stretches / rotates every session alike); a session returning to a place it has already been constrains its own drift.

usage: PYTHONPATH=. python experiments/phase6/intra_constraints.py --repo . --variant az30_rio_win150c100_ctrS --pts <ptsets> --out <dir> --session loop1 [--M 128]
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("payload_compare", HERE / "payload_compare.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)
MIN_GAP = 30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--pts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--M", type=int, default=128)
    a = ap.parse_args()
    s = f"ntu_{a.session}_oculii"
    Z = dict(np.load(a.pts / f"pts_{s}.npz"))
    D = np.load(a.repo.resolve() / "outputs/p5_snail/variants" / a.variant / f"dist_{s}__{s}.npz")["FUSED_W7"]
    idx = np.arange(len(D))
    D = np.where(np.abs(idx[:, None] - idx[None, :]) >= MIN_GAP, D, np.inf)
    W = pc.windows_points(Z, a.M)
    cons = pc.constraints(W, W, D, {"p": Z["p"], "R": Z["R"]})
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / f"constraints_points_{a.M}_{a.session}__{a.session}.npz", q=[c[0] for c in cons], k=[c[1] for c in cons], z=np.array([c[2] for c in cons]).reshape(-1, 3),
             s=[c[3] for c in cons], contrast=[c[4] for c in cons], agree=[c[5] for c in cons])
    ok = [c for c in cons if c[4] >= 3 and c[5] >= 4]
    print(a.session, "queries", len(cons), "accepted (contrast >= 3, agreement >= 4):", len(ok), flush=True)


if __name__ == "__main__":
    main()
