"""E2-g confirmation: paired standard-scale vs longitudinal-only scale.
(a) 20 random 80% edge subsets (seeds 0-19) per dataset; (b) SNAIL 20%/40% wrong-edge corruption, seeds 0-5 (same corruption as E3).
usage: e2g_confirm.py subsets snail|ntu | corrupt"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import time
import csv
from multiprocessing import Pool
import numpy as np
from common import load, hs_kwargs, union_ate, meta, run_dir
from hf_diag import optimise_heading_diag
from e3 import corrupted

MODE = sys.argv[1]
DS = sys.argv[2] if MODE == "subsets" else "snail"
D = None


def job(sp):
    global D
    if D is None:
        D = load(DS)
    E = D["E"]
    if sp["kind"] == "subset":
        rng = np.random.default_rng(sp["seed"])
        keep = rng.random(len(E)) < 0.8
        E = [e for e, k in zip(E, keep) if k]
    else:
        E = corrupted(E, [len(p) for p in D["P"]], sp["frac"], sp["seed"])
    t = time.time()
    P, d = optimise_heading_diag(
        D["P"], E, return_diag=True, long_only=sp["long_only"], **hs_kwargs(D)
    )
    return dict(
        sp,
        dataset=DS,
        n_edges=len(E),
        union_ate_m=union_ate(D, P),
        kept=int((d["edge_weights"] > 0.5).sum()),
        status=d["stages"][-1]["status"],
        elapsed_s=time.time() - t,
    )


if __name__ == "__main__":
    if MODE == "subsets":
        specs = [
            dict(kind="subset", seed=s, long_only=lo, frac=0.0)
            for s in range(20)
            for lo in (False, True)
        ]
    else:
        specs = [
            dict(kind="corrupt", seed=s, long_only=lo, frac=f)
            for f in (0.2, 0.4)
            for s in range(6)
            for lo in (False, True)
        ]
    out = run_dir(f"E2g/{MODE}_{DS}")
    rows = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(job, specs):
            rows.append(r)
            print(
                r["kind"],
                r["seed"],
                r["frac"],
                r["long_only"],
                round(r["union_ate_m"], 2),
                flush=True,
            )
    rows.sort(key=lambda r: (r["frac"], r["seed"], r["long_only"]))
    (out / "trials.json").write_text(json.dumps(rows, indent=2, default=float))
    (out / "meta.json").write_text(json.dumps(meta(mode=MODE, dataset=DS), indent=2))
    with (out / "trials.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["kind", "frac", "seed", "long_only", "union_ate_m", "n_edges", "kept", "status"]
        )
        [
            w.writerow(
                [
                    r[k]
                    for k in (
                        "kind",
                        "frac",
                        "seed",
                        "long_only",
                        "union_ate_m",
                        "n_edges",
                        "kept",
                        "status",
                    )
                ]
            )
            for r in rows
        ]
