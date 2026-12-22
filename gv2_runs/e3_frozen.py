"""E3-3 / E4-4 helper + run: frozen Super4DR pairs, no refitting. usage: e3_frozen.py <label>=<sigma_t:sigma_r_deg|none> ...
Scoring identical to frozen_routes.py: per-session horizontal rigid SE(2) ATE over valid reference samples; mean over the two sessions, then over the three pairs."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import pickle
import sys
import numpy as np
from common import REPO, meta, run_dir
from hf_diag import optimise_heading_diag
from core.consensus.riemannian_admm import Edge


def own_ate(src, tgt):
    R, t = rigid2(src, tgt)
    e = src @ R.T + t - tgt
    return float(np.sqrt(np.mean(np.sum(e**2, 1))))


def rigid2(a, b):
    am, bm = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - am).T @ (b - bm))
    c = np.eye(2)
    c[1, 1] = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ c @ u.T
    return R, bm - R @ am


def pl_of(p0, pb):
    A = p0[:, :2] - p0[0, :2]
    B = pb[:, :2] - pb[0, :2]
    U, _, Vt = np.linalg.svd(A.T @ B)
    R2 = Vt.T @ U.T
    if np.linalg.det(R2) < 0:
        Vt[-1] *= -1
        R2 = Vt.T @ U.T
    th = float(np.arctan2(R2[1, 0], R2[0, 0]))
    c, s = np.cos(th), np.sin(th)
    return (pb[0, 0] - (c * p0[0, 0] - s * p0[0, 1]), pb[0, 1] - (s * p0[0, 0] + c * p0[0, 1]), th)


def load_pairs():
    return pickle.load(open(REPO / "gv2_runs/cache/frozen_pairs.pkl", "rb"))


def solve_pair(pr, anchor=None, **kw):
    E = [Edge(e[0], e[1], e[2], e[3], e[4], 1.39, np.radians(0.91)) for e in pr["selected"]]
    pl = [pl_of(p, q) for p, q in zip(pr["poses"], pr["placed"])]
    P, d = optimise_heading_diag(
        pr["poses"],
        E,
        50,
        times=pr["times"],
        placement_init=pl,
        rate_prior=(1e-3,),
        scale_prior=(0.3,),
        scale_rate_prior=(3e-2,),
        bias_prior=(5e-4,),
        odom_anchor=anchor,
        return_diag=True,
        **kw,
    )
    return P, d, E


def score(pr, poses):
    a = [own_ate(poses[i][pr["valids"][i], :2], pr["refs"][i][pr["valids"][i]]) for i in range(2)]
    return a, float(np.mean(a))


if __name__ == "__main__":
    pairs = load_pairs()
    out = run_dir("E3/frozen_superdr")
    rows = []
    configs = {"placement_only": "place"}
    for tok in sys.argv[1:]:
        lab, v = tok.split("=")
        configs[lab] = v
    for lab, v in configs.items():
        row = dict(label=lab, pairs=[])
        for pr in pairs:
            if v == "place":
                a, m = score(pr, pr["placed"])
                row["pairs"].append(dict(pair=pr["pair"], edges=len(pr["selected"]), ate=a, mean=m))
                continue
            anchor = (
                None
                if v == "none"
                else (float(v.split(":")[0]), np.radians(float(v.split(":")[1])), 1)
            )
            P, d, E = solve_pair(pr, anchor)
            a, m = score(pr, P)
            row["pairs"].append(
                dict(
                    pair=pr["pair"],
                    edges=len(E),
                    kept=int((d["edge_weights"] > 0.5).sum()),
                    ate=a,
                    mean=m,
                    nfev=d["nfev_total"],
                    status=d["stages"][-1]["status"],
                    optimality=d["stages"][-1]["optimality"],
                )
            )
        row["mean_over_pairs"] = float(np.mean([p["mean"] for p in row["pairs"]]))
        rows.append(row)
        print(
            json.dumps({k: row[k] for k in ("label", "mean_over_pairs")}),
            [round(p["mean"], 3) for p in row["pairs"]],
            flush=True,
        )
    (out / "frozen.json").write_text(json.dumps(rows, indent=2, default=float))
    (out / "meta.json").write_text(json.dumps(meta(configs=configs), indent=2))
