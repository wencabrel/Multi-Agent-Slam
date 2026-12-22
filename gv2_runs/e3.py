"""E3 hybrid anchoring (and E5 GNC release schedule) on SNAIL: clean grid, corruption seeds, frozen-route transfer, generic control.
usage: e3.py grid | corrupt <sig_t:sig_r_deg,...> | baseline | e5 | generic
Corruption protocol identical to standalone_eval/central_backend_audit/robustness_trials.py::corrupted_edges (seeds 0..5; fractions 0.2/0.4)."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json
import sys
import time
from multiprocessing import Pool
import numpy as np
from common import PRIORS, load, hs_kwargs, union_ate, per_session_ate, meta, run_dir
from hf_diag import optimise_heading_diag

D = None


def corrupted(edges, lengths, fraction, seed):
    rng = np.random.default_rng(seed)
    out = []
    cls = type(edges[0])
    for e in edges:
        tgt = int(rng.integers(0, lengths[e.pb])) if rng.random() < fraction else e.ib
        out.append(cls(e.pa, e.ia, e.pb, tgt, e.z, e.st, e.sr))
    return out


def job(spec):
    global D
    if D is None:
        D = load("snail")
    frac, seed = spec["frac"], spec["seed"]
    E = D["E"] if frac == 0 else corrupted(D["E"], [len(p) for p in D["P"]], frac, seed)
    kw = hs_kwargs(D)
    t = time.time()
    P, d = optimise_heading_diag(
        D["P"],
        E,
        return_diag=True,
        odom_anchor=spec.get("anchor"),
        release_after=spec.get("release", 0),
        freeze=spec.get("freeze"),
        long_only=spec.get("long_only", False),
        **kw,
    )
    # true-wrong flags (an edge is wrong if its target index was redrawn and differs from the original)
    wrong = np.array([ea.ib != eb.ib for ea, eb in zip(D["E"], E)])
    w = d["edge_weights"] > 0.5
    return dict(
        spec,
        union_ate_m=union_ate(D, P),
        per_session_m=per_session_ate(D, P),
        kept_edges=int(w.sum()),
        n_wrong_injected=int(wrong.sum()),
        wrong_kept=int((w & wrong).sum()),
        right_rejected=int((~w & ~wrong).sum()),
        nfev_total=d["nfev_total"],
        njev_total=d["njev_total"],
        gnc_iters=d["gnc_iters"],
        final_status=d["stages"][-1]["status"],
        final_optimality=d["stages"][-1]["optimality"],
        elapsed_s=time.time() - t,
    )


def run(specs, exp, procs=6):
    out = run_dir(exp)
    rows = []
    with Pool(procs) as pool, (out / "trials.jsonl").open("a") as fh:
        for r in pool.imap_unordered(job, specs):
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            rows.append(r)
            print(
                json.dumps(
                    {
                        k: r[k]
                        for k in (
                            "anchor",
                            "release",
                            "frac",
                            "seed",
                            "union_ate_m",
                            "kept_edges",
                            "elapsed_s",
                        )
                        if k in r
                    }
                ),
                flush=True,
            )
    (out / "meta.json").write_text(
        json.dumps(
            meta(exp=exp, n=len(specs), **{k: str(v) for k, v in PRIORS["snail"].items()}), indent=2
        )
    )
    import csv

    keys = [
        "anchor",
        "release",
        "frac",
        "seed",
        "union_ate_m",
        "kept_edges",
        "n_wrong_injected",
        "wrong_kept",
        "right_rejected",
        "nfev_total",
        "gnc_iters",
        "final_status",
        "final_optimality",
        "elapsed_s",
    ]
    with (out / "trials.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(keys)
        for r in sorted(
            rows, key=lambda r: (str(r.get("anchor")), str(r.get("release")), r["frac"], r["seed"])
        ):
            wr.writerow([r.get(k) for k in keys])
    return out, rows


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "grid":  # E3-1: clean anchor grid
        specs = [
            dict(anchor=(st, np.radians(sr), 1), anchor_label=f"{st}m/{sr}deg", frac=0.0, seed=0)
            for st in (0.1, 0.3, 1.0, 3.0)
            for sr in (0.5, 1.0, 3.0)
        ]
        run(specs, "E3/grid_clean")
    elif (
        mode == "baseline"
    ):  # no-anchor reproduction of the published corruption table, same harness
        specs = [dict(anchor=None, frac=f, seed=s) for f in (0.2, 0.4) for s in range(6)]
        run(specs, "E3/baseline_no_anchor")
    elif mode == "corrupt":
        settings = [tuple(map(float, s.split(":"))) for s in sys.argv[2].split(",")]
        specs = [
            dict(anchor=(st, np.radians(sr), 1), anchor_label=f"{st}m/{sr}deg", frac=f, seed=s)
            for (st, sr) in settings
            for f in (0.2, 0.4)
            for s in range(6)
        ]
        run(specs, "E3/corrupt")
    elif mode == "e5":
        specs = [
            dict(anchor=None, release=n, frac=0.2, seed=s) for n in (0, 3, 10, 30) for s in range(6)
        ]
        run(specs, "E5/gnc_release")
