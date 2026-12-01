"""Phase 6: ADMM hyper-parameter sweep on the guideline grid (rho_init x rho_max x tol) on the three-session NTU graph, drift-field ADMM.

Each combination runs experiments/phase6/admm_eval.py (rho grows geometrically from rho_init to rho_max over 30 iterations, over-relaxation 1.8, knots every 50 keyframes,
at most 150 iterations).  Collected per combination: iterations until primal < tol AND consensus change < tol, objective over the centralised optimum, ATE per session of the ADMM
and of the centralised solution, and the guideline's score = convergence rate (1 / iterations) x fused-ATE ratio (centralised ATE / ADMM ATE, mean over sessions).
Writes <out>/sweep.json.

usage: PYTHONPATH=. python experiments/run_admm_sweep.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache> --out <dir> [--parallel 10]
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

RHO_INIT = (0.1, 0.3, 1.0, 3.0, 10.0)
RHO_MAX = (10.0, 100.0, 1000.0)
TOL = (1e-3, 1e-4, 1e-5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--extra", nargs="*", default=[], help="extra (rho_init, rho_max, tol) combinations outside the grid, as 'r,rm,t'")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    combos = list(itertools.product(RHO_INIT, RHO_MAX, TOL)) + [tuple(float(x) for x in e.split(",")) for e in a.extra]
    procs, results = [], []

    def collect(p, combo, log):
        p.wait()
        line = [l for l in log.read_text().splitlines() if l.startswith("{")]
        if not line:
            results.append({"rho_init": combo[0], "rho_max": combo[1], "tol": combo[2], "error": log.read_text()[-300:]})
            return
        d = json.loads(line[-1])
        c, m = d["ate_m"]["centralised"], d["ate_m"]["admm"]
        ratio = sum(c[k] / m[k] for k in c) / len(c)
        it = d["iterations_to_tol"]
        results.append({"rho_init": combo[0], "rho_max": combo[1], "tol": combo[2], "iterations_to_tol": it, "objective_over_centralised": d["objective"]["admm_over_centralised"],
                        "primal_last": d["primal_residual_m_last"], "ate_admm": m, "ate_centralised": c, "ate_ratio": round(ratio, 4), "score": round((1.0 / it) * ratio, 5) if it else 0.0})

    running = []
    for combo in combos:
        log = a.out / f"r{combo[0]}_m{combo[1]}_t{combo[2]}.log"
        cmd = [sys.executable, str(a.repo / "experiments/phase6/admm_eval.py"), "--repo", str(a.repo), "--variant", a.variant, "--cache", str(a.cache), "--knots", "50", "--rho", str(combo[0]),
               "--rho-max", str(combo[1]), "--tol", str(combo[2]), "--alpha", "1.8", "--grow-iters", "30", "--iters", "150", "--no-adapt"]
        p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env={"PYTHONPATH": str(a.repo), "PYTHONNOUSERSITE": "1", "PATH": "/usr/bin:/bin"})
        running.append((p, combo, log))
        while len(running) >= a.parallel:
            collect(*running.pop(0))
    for r in running:
        collect(*r)
    (a.out / "sweep.json").write_text(json.dumps(results, indent=1))
    ok = [r for r in results if "score" in r]
    for r in sorted(ok, key=lambda r: -r["score"])[:8]:
        print(r["rho_init"], r["rho_max"], r["tol"], "iters", r["iterations_to_tol"], "obj/central", r["objective_over_centralised"], "ATE ratio", r["ate_ratio"], "score", r["score"])
    print("converged to tol:", sum(1 for r in ok if r["iterations_to_tol"]), "of", len(ok))


if __name__ == "__main__":
    main()
