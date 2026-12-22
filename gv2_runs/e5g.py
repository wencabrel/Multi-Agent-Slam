"""E2-g (longitudinal-only scale) combined with the E5 GNC release schedule, SNAIL.
Runs: longitudinal x N in {0,3,10,30} at 20% wrong (seeds 0-5); and N=10 for BOTH variants at clean and 40% wrong (the E5 run did not cover those)."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import time
import csv
from multiprocessing import Pool
from common import load, hs_kwargs, union_ate, meta, run_dir
from hf_diag import optimise_heading_diag
from e3 import corrupted

D = None


def job(sp):
    global D
    if D is None:
        D = load("snail")
    E = (
        D["E"]
        if sp["frac"] == 0
        else corrupted(D["E"], [len(p) for p in D["P"]], sp["frac"], sp["seed"])
    )
    t = time.time()
    P, d = optimise_heading_diag(
        D["P"],
        E,
        return_diag=True,
        long_only=sp["long_only"],
        release_after=sp["release"],
        **hs_kwargs(D),
    )
    return dict(
        sp,
        union_ate_m=union_ate(D, P),
        kept=int((d["edge_weights"] > 0.5).sum()),
        status=d["stages"][-1]["status"],
        nfev=d["nfev_total"],
        elapsed_s=time.time() - t,
    )


if __name__ == "__main__":
    specs = [
        dict(long_only=True, release=n, frac=0.2, seed=s) for n in (0, 3, 10, 30) for s in range(6)
    ]
    specs += [dict(long_only=lo, release=10, frac=0.0, seed=0) for lo in (False, True)]
    specs += [
        dict(long_only=lo, release=10, frac=0.4, seed=s) for lo in (False, True) for s in range(6)
    ]
    out = run_dir("E2g/with_E5_schedule")
    rows = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(job, specs):
            rows.append(r)
            print(
                r["long_only"],
                r["release"],
                r["frac"],
                r["seed"],
                round(r["union_ate_m"], 2),
                flush=True,
            )
    rows.sort(key=lambda r: (r["frac"], r["long_only"], r["release"], r["seed"]))
    (out / "trials.json").write_text(json.dumps(rows, indent=2, default=float))
    (out / "meta.json").write_text(json.dumps(meta(), indent=2))
    with (out / "trials.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["long_only", "release", "frac", "seed", "union_ate_m", "kept", "status", "nfev"]
        )
        [
            w.writerow(
                [
                    r[k]
                    for k in (
                        "long_only",
                        "release",
                        "frac",
                        "seed",
                        "union_ate_m",
                        "kept",
                        "status",
                        "nfev",
                    )
                ]
            )
            for r in rows
        ]
