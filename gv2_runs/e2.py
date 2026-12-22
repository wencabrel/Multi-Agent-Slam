"""E2 field-vs-prior decomposition, one run per cell, GNC, joint alignment. usage: e2.py snail|ntu"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import time
import csv
from multiprocessing import Pool
from common import PRIORS, load, hs_kwargs, union_ate, per_session_ate, meta, run_dir
from hf_diag import optimise_heading_diag

D = None
DS = sys.argv[1] if len(sys.argv) > 1 else "snail"


def job(c):
    global D
    if D is None:
        D = load(DS)
    cfg = dict(c)
    idn = cfg.pop("id")
    freeze = cfg.pop("freeze", None)
    lo = cfg.pop("long_only", False)
    rrx = cfg.pop("rr_mult", 1.0)
    srx = cfg.pop("sr_mult", 1.0)
    kw = hs_kwargs(
        D,
        rr=PRIORS[DS]["rr"] * rrx,
        sr=PRIORS[DS]["sr"] * srx,
        **{"spacing": cfg.get("spacing", 50), "scale_prior": cfg.get("scale_prior", 0.3)},
    )
    t = time.time()
    P, d = optimise_heading_diag(
        D["P"], D["E"], return_diag=True, freeze=freeze, long_only=lo, **kw
    )
    return dict(
        id=idn,
        dataset=DS,
        cfg=c,
        union_ate_m=union_ate(D, P),
        per_session_m=per_session_ate(D, P),
        kept=int((d["edge_weights"] > 0.5).sum()),
        nfev=d["nfev_total"],
        status=d["stages"][-1]["status"],
        optimality=d["stages"][-1]["optimality"],
        elapsed_s=time.time() - t,
    )


if __name__ == "__main__":
    cells = [dict(id="E1-incumbent")]
    cells += [
        dict(id="E2-a_scale_only", freeze="bias"),
        dict(id="E2-b_bias_only", freeze="scale"),
        dict(id="E2-c_placement_only", freeze="both"),
    ]
    cells += [dict(id=f"E2-d_spacing{s}", spacing=s) for s in (25, 100, 200)]
    cells += [dict(id=f"E2-e_scaleprior{p}", scale_prior=p) for p in (0.1, 0.03, 0.02)]
    cells += [dict(id=f"E2-f_rate_x{m}", rr_mult=m) for m in (0.1, 10)] + [
        dict(id=f"E2-f_scalerate_x{m}", sr_mult=m) for m in (0.1, 10)
    ]
    cells += [dict(id="E2-g_longitudinal_scale", long_only=True)]
    out = run_dir(f"E2/{DS}")
    rows = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(job, cells):
            rows.append(r)
            print(r["id"], round(r["union_ate_m"], 3), r["kept"], r["status"], flush=True)
    rows.sort(key=lambda r: r["id"])
    (out / "results.json").write_text(json.dumps(rows, indent=2, default=float))
    (out / "meta.json").write_text(json.dumps(meta(dataset=DS, **PRIORS[DS]), indent=2))
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "union_ate_m", "kept", "nfev", "status", "optimality", "elapsed_s"])
        [
            w.writerow(
                [
                    r[k]
                    for k in (
                        "id",
                        "union_ate_m",
                        "kept",
                        "nfev",
                        "status",
                        "optimality",
                        "elapsed_s",
                    )
                ]
            )
            for r in rows
        ]
