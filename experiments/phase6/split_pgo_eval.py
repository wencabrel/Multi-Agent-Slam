"""Phase 6: pseudo-multi-agent split (guideline stress test): one session cut into two chunks that act as two agents.

Chunk 0 = keyframes [0, h), chunk 1 = [h, N), h = N // 2.  No odometry edge crosses the cut and a candidate must lie in the other chunk and at least MIN_GAP
keyframes away (a neighbour of the cut would match trivially); the matching, the acceptance rule, the sigmas and the solver are those of
multisession_pgo_eval.py.  Scored per chunk (each chunk's own Umeyama ATE) before / after, with the wrong-edge control.

usage: PYTHONPATH=. python experiments/phase6/split_pgo_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache> --session loop2 --sigmas 0.141 0.578 1.39 0.91
       (sigmas: odometry t [m/10 m], odometry r [deg/10 m], inter-session t [m], inter-session r [deg] from a different session's calibration)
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
MIN_GAP = 30


def sub(S, a, b):
    return {k: (v[a:b] if isinstance(v, np.ndarray) else v) for k, v in S.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--sigmas", type=float, nargs=4, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    st_o, sr_o, st_x, sr_x = a.sigmas[0], np.radians(a.sigmas[1]), a.sigmas[2], np.radians(a.sigmas[3])
    S = m.load_session(repo, a.session)
    n = len(S["pose"])
    h = n // 2
    idx = np.arange(n)
    allowed = ((idx[:, None] < h) != (idx[None, :] < h)) & (np.abs(idx[:, None] - idx[None, :]) >= MIN_GAP)
    rng = np.random.default_rng(0)
    cons = m.constraints(repo, a.variant, a.cache, a.session, a.session, S, S, rng, allowed=allowed, tag="_split")   # (q, k, z): pose of q in k's frame
    odo = [(k, k + 1, relative(S["pose"][k], S["pose"][k + 1]), st_o, sr_o) for k in range(n - 1) if k != h - 1]       # no edge across the cut
    inter = [(k, q, z, st_x, sr_x, s) for q, k, z, s in cons]
    A, B = sub(S, 0, h), sub(S, h, n)
    ate = lambda P: {"chunk0": round(float(m.ate_of(A, P[:h])), 2), "chunk1": round(float(m.ate_of(B, P[h:])), 2)}
    out = {"session": a.session, "keyframes": n, "cut": h, "accepted_constraints": len(inter)}
    if not inter:
        print(json.dumps(out)); return
    i, j, z, *_ = max(inter, key=lambda e: e[5])
    P0 = S["pose"].copy()
    P0 = align_session(P0, slice(h, None), i, j, z) if j >= h else align_session(P0, slice(h, None), j, i, inverse(z))
    out["chunks_alone_ate_m"] = ate(S["pose"])
    out["odometry_only_after_alignment"] = ate(optimise(P0, odo))
    out["fused"] = ate(optimise(P0, odo + [e[:5] for e in inter]))
    wrong = [((i, int(rng.integers(h, n)), z, a_, b_) if j >= h else (int(rng.integers(0, h)), j, z, a_, b_)) for (i, j, z, a_, b_, _s) in inter]
    whole = lambda P: round(float(m.ate_of(S, P)), 2)
    P_odo, P_fused, P_wrong = optimise(P0, odo), optimise(P0, odo + [e[:5] for e in inter]), optimise(P0, odo + wrong)
    cut_edge = [(h - 1, h, relative(S["pose"][h - 1], S["pose"][h]), st_o, sr_o)]
    P_single = optimise(S["pose"].copy(), odo + cut_edge + [e[:5] for e in inter])
    out["random_wrong_edges"] = ate(P_wrong)
    out["whole_trajectory_ate_m"] = {"unsplit_odometry (single agent, no closures)": whole(S["pose"]), "two_agents_aligned_by_the_best_constraint_only (this constraint is itself a start-to-end closure; confounded)": whole(P_odo),
                                      "two_agents_fused": whole(P_fused), "two_agents_random_wrong_edges": whole(P_wrong), "single_agent_with_the_same_closures": whole(P_single)}
    # clean single-agent comparison (odometry cut edge kept, start from the raw odometry): the effect of the closures themselves
    cl = [e[:5] for e in inter]
    odo1 = odo + cut_edge
    best = max(inter, key=lambda e: e[5])[:5]
    rand = [whole(optimise(S["pose"].copy(), odo1 + [(int(rng.integers(0, n)), int(rng.integers(0, n)), e[2], e[3], e[4]) for e in cl])) for _ in range(3)]
    out["single_agent_ate_m"] = {"odometry_only": whole(S["pose"]), "plus_best_1_closure": whole(optimise(S["pose"].copy(), odo1 + [best])), f"plus_all_{len(cl)}_verified_closures": whole(P_single),
                                 "plus_every_10th_closure": whole(optimise(S["pose"].copy(), odo1 + cl[::10])), "plus_same_number_of_closures_with_random_node_pairs (3 draws)": rand}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
