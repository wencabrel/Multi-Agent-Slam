"""Phase 6: Table 4 under both alignment protocols, side by side with Fast-LIO.

Fast-LIO is a single-session estimator, so it is scored per session: each session gets its own rigid 2-D alignment to the keyframe reference.
Our fused trajectories are scored two ways on the same keyframes:
  own alignment   one rigid alignment per session (the protocol Fast-LIO is scored with: the like-for-like comparison)
  joint alignment ONE rigid alignment shared by the three sessions (stricter: it also scores how well the sessions are registered to each other;
                  Fast-LIO's sessions are not registered to each other, so it cannot be scored this way)
Fast-LIO's per-session ATE is read from outputs/baselines/fastlio_table4.json.

usage: PYTHONPATH=. python experiments/phase6/table4_alignment_eval.py <payload_dir> [<payload_dir> ...]
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fig = _load("experiments/phase6/figure_real_data.py", "fig")
ee = fig.ee


def rmse(x, r):
    return float(np.sqrt(np.mean(np.sum((x - r) ** 2, axis=1))))


def scores(P, F, ref):
    """-> (odometry own-alignment, fused own-alignment, fused joint-alignment), per session, 2-D RMSE (m)."""
    n = len(P)
    own_o = [ee.rigid2(P[i][:, :2], ref[i]) for i in range(n)]
    own_f = [ee.rigid2(F[i][:, :2], ref[i]) for i in range(n)]
    R, t = ee.rigid2(np.concatenate([x[:, :2] for x in F]), np.concatenate(ref))
    odo = [rmse(P[i][:, :2] @ own_o[i][0].T + own_o[i][1], ref[i]) for i in range(n)]
    fo = [rmse(F[i][:, :2] @ own_f[i][0].T + own_f[i][1], ref[i]) for i in range(n)]
    fj = [rmse(F[i][:, :2] @ R.T + t, ref[i]) for i in range(n)]
    return odo, fo, fj


if __name__ == "__main__":
    fl = json.load(open(REPO / "outputs/baselines/fastlio_table4.json"))
    for d in sys.argv[1:]:
        names, P, ref, edges, _tkf, _caches = ee.load_ntu(REPO, Path(d))
        _Pb, F = fig.fuse(P, edges)
        odo, fo, fj = scores(P, F, ref)
        print(Path(d).name, f"({len(edges)} edges)")
        print(f"  {'':8s}{'odometry':>10s}{'fused own':>11s}{'fused joint':>13s}{'Fast-LIO':>10s}")
        for i, n in enumerate(names):
            print(
                f"  {n:8s}{odo[i]:10.2f}{fo[i]:11.2f}{fj[i]:13.2f}{fl[n]['fastlio_per_session']:10.2f}"
            )
