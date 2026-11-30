"""Phase 6: do reference-free variance components recover the class sigmas and the fusion gain?  (reference only for ATE and for comparing the estimated sigmas)

Three-session graph (as three_session_pgo_eval.py / admm_eval.py), drift-field parametrisation (knots every 50 keyframes), centralised solves.  Starting points:
 - uninformative: every sigma 1 m / 1 deg, all inter-session edges one class;  - the earlier single inter-session sigma (1.39 m / 0.91 deg);  - the class sigmas
 calibrated against the reference (3.08 m / 1.43 deg same, 6.05 m / 2.39 deg opposite; odometry 0.141 m / 0.578 deg).
Reported: estimated sigmas, ATE of the fused result, against the reference-calibrated solution and the odometry; control: random wrong edges.

usage: PYTHONPATH=. python experiments/phase6/variance_components_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.consensus.variance_components import estimate

spec = importlib.util.spec_from_file_location("admm_eval", Path(__file__).resolve().parent / "admm_eval.py")
a_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a_)
m = a_.m
R = np.radians


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--knots", type=int, default=50)
    a = ap.parse_args()
    repo = a.repo.resolve()
    S, P0, odo_e, inter = a_.build(repo, a.variant, a.cache, (3.08, 1.43, 6.05, 2.39), (0.141, 0.578))
    odo = odo_e
    edges = [(e.pa, e.ia, e.pb, e.ib, e.z) for e in inter]
    ate = lambda P: {n: round(float(m.ate_of(S[n], P[i])), 2) for i, n in enumerate(a_.NAMES)}
    out = {"edges": len(edges), "ate_m_odometry": ate(P0)}
    starts = {"uninformative (1 m / 1 deg everywhere)": dict(odo=(1.0, R(1.0)), same=(1.0, R(1.0)), opp=(1.0, R(1.0))),
              "single sigma used earlier (1.39 m / 0.91 deg)": dict(odo=(0.141, R(0.578)), same=(1.39, R(0.91)), opp=(1.39, R(0.91))),
              "calibrated against the reference": dict(odo=(0.141, R(0.578)), same=(3.08, R(1.43)), opp=(6.05, R(2.39)))}
    for name, sig0 in starts.items():
        sig, P, hist = estimate(P0, odo, edges, a.knots, sig0)
        out[name] = {"final_sigma": {k: (round(v[0], 3), round(float(np.degrees(v[1])), 3)) for k, v in sig.items()}, "iterations": len(hist), "ate_m_fused": ate(P)}
        print(json.dumps({name: out[name]}), flush=True)
    # control: random wrong edges, uninformative start
    rng = np.random.default_rng(0)
    wrong = [(pa, ia, pb, int(rng.integers(0, len(P0[pb]))), z) for (pa, ia, pb, ib, z) in edges]
    sig, P, hist = estimate(P0, odo, wrong, a.knots, starts["uninformative (1 m / 1 deg everywhere)"])
    print(json.dumps({"control_random_wrong_edges_uninformative_start": {"final_sigma": {k: (round(v[0], 3), round(float(np.degrees(v[1])), 3)) for k, v in sig.items()}, "ate_m_fused": ate(P)}}), flush=True)
    print(json.dumps({"summary": out["ate_m_odometry"]}), flush=True)


if __name__ == "__main__":
    main()
