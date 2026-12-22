"""E3-4: generic-field control (standalone_eval backend.optimise_generic, world_field + prior + GNC) re-run on the SAME corrupted edges/seeds, plus the frozen Super4DR pairs."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import json
import csv

AUD = "/home/wen/Desktop/4D-Super/standalone_eval/central_backend_audit"
sys.path.insert(0, AUD)
sys.path.insert(0, "/home/wen/Desktop/4D-Super")
sys.path.insert(0, "/home/wen/Desktop/4D-Super/gv2_runs")
from multiprocessing import Pool
import run_factorial as rf
from robustness_trials import corrupted_edges

P = None


def job(spec):
    global P
    if P is None:
        P = rf.load_problem()
    _, placed, refs, times, odo, edges = P
    ed = (
        edges
        if spec["frac"] == 0
        else corrupted_edges(edges, [len(p) for p in placed], spec["frac"], spec["seed"])
    )
    cor, kept, info = rf.solve_generic(placed, odo, ed, "world_field", True, False, "gnc")
    return dict(
        spec,
        union_ate_m=rf.union_ate(cor, refs),
        converged=bool(info["success"]),
        kept_edges=int(info.get("kept_edges", len(kept))),
        elapsed_s=info["elapsed_s"],
    )


if __name__ == "__main__":
    from common import run_dir, meta

    out = run_dir("E3/generic_control")
    specs = [dict(frac=0.0, seed=0)] + [dict(frac=f, seed=s) for f in (0.2, 0.4) for s in range(6)]
    rows = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(job, specs):
            rows.append(r)
            print(r["frac"], r["seed"], round(r["union_ate_m"], 3), flush=True)
    rows.sort(key=lambda r: (r["frac"], r["seed"]))
    (out / "trials.json").write_text(json.dumps(rows, indent=2, default=float))
    (out / "meta.json").write_text(json.dumps(meta(), indent=2))
    with (out / "trials.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frac", "seed", "union_ate_m", "converged", "kept_edges"])
        [
            w.writerow([r["frac"], r["seed"], r["union_ate_m"], r["converged"], r["kept_edges"]])
            for r in rows
        ]
