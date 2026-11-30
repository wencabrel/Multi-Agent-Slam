"""Phase 6: fusion of all three NTU loops in one pose graph (reference only for scoring).

Constraints between every ordered pair of sessions (multisession_pgo_eval.constraints: verify_bev + refine_transform, accepted at correlation >= 0.6 and >= 4 of
5 candidates agreeing).  Loop1 is the reference frame (first pose fixed); loop2 and loop3 are initialised from their best constraint to an already placed
session.  Sigmas are given (calibrated earlier on loop3 and loop3->loop2): with three sessions in the graph no calibration pair is independent of the
evaluation, which is a disclosed limitation.  Scored per session (traj_eval.ate after per-session Umeyama), with the wrong-edge control.

usage: PYTHONPATH=. python experiments/phase6/three_session_pgo_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache> --sigmas 0.141 0.578 1.39 0.91
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.consensus.trajectory_pgo import align_session, inverse, optimise, relative

spec = importlib.util.spec_from_file_location("multisession_pgo_eval", Path(__file__).resolve().parent / "multisession_pgo_eval.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
NAMES = ("loop1", "loop2", "loop3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--sigmas", type=float, nargs=4, required=True)
    ap.add_argument("--class-sigmas", type=float, nargs=4, default=None, help="inter-session sigma by the fitted relative heading (same < 45 deg: t [m], r [deg]; opposite > 135 deg: t, r); replaces the single inter-session sigma")
    a = ap.parse_args()
    repo = a.repo.resolve()
    st_o, sr_o, st_x, sr_x = a.sigmas[0], np.radians(a.sigmas[1]), a.sigmas[2], np.radians(a.sigmas[3])
    S = {n: m.load_session(repo, n) for n in NAMES}
    off, o = {}, 0
    for n in NAMES:
        off[n] = o
        o += len(S[n]["pose"])
    N = o
    rng = np.random.default_rng(0)
    inter = []                                                     # (node i, node j, z, st, sr, score): pose of node j in node i's frame
    per_pair = {}
    for A in NAMES:
        for B in NAMES:
            if A == B:
                continue
            cons = m.constraints(repo, a.variant, a.cache, A, B, S[A], S[B], rng)
            per_pair[f"{A}->{B}"] = len(cons)
            for q, k, z, s in cons:
                st, sr = st_x, sr_x
                if a.class_sigmas is not None:
                    opp = abs(z[2]) > np.pi / 2
                    st, sr = (a.class_sigmas[2], np.radians(a.class_sigmas[3])) if opp else (a.class_sigmas[0], np.radians(a.class_sigmas[1]))
                inter.append((off[B] + k, off[A] + q, z, st, sr, s))
    P0 = np.vstack([S[n]["pose"] for n in NAMES])
    odo = []
    for n in NAMES:
        P = S[n]["pose"]
        odo += [(off[n] + k, off[n] + k + 1, relative(P[k], P[k + 1]), st_o, sr_o) for k in range(len(P) - 1)]
    sess_of = lambda node: next(n for n in NAMES[::-1] if node >= off[n])
    placed = {"loop1"}
    for n in ("loop2", "loop3"):                                    # place in the reference frame from the best constraint to an already placed session
        cand = [e for e in inter if (sess_of(e[0]) in placed) != (sess_of(e[1]) in placed) and n in (sess_of(e[0]), sess_of(e[1]))]
        i, j, z, *_ = max(cand, key=lambda e: e[5])
        rows = slice(off[n], off[n] + len(S[n]["pose"]))
        P0 = align_session(P0, rows, i, j, z) if sess_of(j) == n else align_session(P0, rows, j, i, inverse(z))
        placed.add(n)
    ate = lambda P: {n: round(float(m.ate_of(S[n], P[off[n] : off[n] + len(S[n]["pose"])])), 2) for n in NAMES}
    edges = odo + [e[:5] for e in inter]
    wrong = []
    for (i, j, z, st, sr, _s) in inter:                             # same edges, the database node replaced by a random node of its session
        sn = sess_of(i)
        wrong.append((off[sn] + int(rng.integers(0, len(S[sn]["pose"]))), j, z, st, sr))
    out = {"constraints_per_ordered_pair": per_pair, "ate_m_odometry": {n: round(float(m.ate_of(S[n], S[n]["pose"])), 2) for n in NAMES},
           "ate_m_fused": ate(optimise(P0, edges)), "ate_m_random_wrong_edges": ate(optimise(P0, odo + wrong))}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
