"""E1 provenance of the incumbent: diagnostics, union ATE at the zero-field initialisation, knot magnitudes, edge weights, Huber reference."""

import json
import sys
import time
import numpy as np
from common import load, hs_kwargs, union_ate, per_session_ate, meta, run_dir
from hf_diag import optimise_heading_diag


def main(dataset):
    D = load(dataset)
    out = run_dir(f"E1/{dataset}")
    kw = hs_kwargs(D)
    t = time.time()
    P, d = optimise_heading_diag(D["P"], D["E"], return_diag=True, **kw)
    el = time.time() - t
    ate = union_ate(D, P)
    x0ate = union_ate(D, d["x0_poses"])
    plate = union_ate(D, D["Pb"])
    b = d["b_knots"]
    s = d["s_knots"]
    t = time.time()
    PH = optimise_heading_diag(D["P"], D["E"], gnc_c2=None, **kw)
    elh = time.time() - t
    res = dict(
        dataset=dataset,
        n_edges=len(D["E"]),
        n_knots=[len(k) for k in d["knots"]],
        n_unknowns=int(len(d["x_final"])),
        nfev_total=d["nfev_total"],
        njev_total=d["njev_total"],
        gnc_iters=d["gnc_iters"],
        stages=d["stages"],
        elapsed_s=el,
        union_ate_final_m=ate,
        union_ate_zero_field_init_m=x0ate,
        union_ate_place_sessions_Pb_m=plate,
        per_session_final_m=per_session_ate(D, P),
        per_session_zero_field_m=per_session_ate(D, d["x0_poses"]),
        max_abs_b_deg_per_s=[float(np.degrees(np.abs(v).max())) for v in b],
        max_abs_s_percent=[float(100 * np.abs(v).max()) for v in s],
        b_knots_rad_s=[v.tolist() for v in b],
        s_knots=[v.tolist() for v in s],
        placement_deltas=d["placement"].tolist(),
        edge_weights_sum=float(d["edge_weights"].sum()),
        edges_rejected=int((d["edge_weights"] < 0.5).sum()),
        huber_union_ate_m=union_ate(D, PH),
        huber_elapsed_s=elh,
        meta=meta(dataset=dataset, **kw_serial(kw)),
    )
    (out / "diag.json").write_text(json.dumps(res, indent=2, default=float))
    np.savez(
        out / "b_s_knots.npz",
        **{f"b_{i}": v for i, v in enumerate(b)},
        **{f"s_{i}": v for i, v in enumerate(s)},
        **{f"knots_{i}": k for i, k in enumerate(d["knots"])},
    )
    np.savez_compressed(
        out / "J_final.npz", J=d["J_final"], **{k: v for k, v in d["row_blocks"].items()}
    )
    np.savez(out / "edge_weights.npz", w=d["edge_weights"])
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "dataset",
                    "union_ate_final_m",
                    "union_ate_zero_field_init_m",
                    "union_ate_place_sessions_Pb_m",
                    "huber_union_ate_m",
                    "nfev_total",
                    "njev_total",
                    "gnc_iters",
                    "edge_weights_sum",
                    "n_edges",
                    "max_abs_b_deg_per_s",
                    "max_abs_s_percent",
                )
            },
            indent=1,
        ),
        flush=True,
    )


def kw_serial(kw):
    return {
        k: (
            v
            if not isinstance(v, (list, np.ndarray))
            or k in ("rate_prior", "scale_prior", "scale_rate_prior")
            else "<array>"
        )
        for k, v in kw.items()
        if k not in ("times", "placement_init")
    }


if __name__ == "__main__":
    main(sys.argv[1])
