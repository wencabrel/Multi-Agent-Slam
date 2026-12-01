"""Phase 6: false positives of the accepted inter-session edges, by direction class, against the reference (scoring only).

For the final acceptance rule (contrast >= 3, agreement >= 4 of the 5 best candidates) on NTU (point payload, M = 64 / 128) and SNAIL, every accepted edge is classified by its fitted
relative heading (same < 90 deg, opposite > 90 deg) and its relative-pose translation error against the reference is reported: median, shares above 5 / 10 / 20 / 30 m, and the
number of edges.  The reference's own alignment noise on opposite passes (~6.5 m, measured earlier) is the floor below which an error cannot be called a false positive.

usage: PYTHONPATH=. python experiments/phase6/edge_fp_eval.py --repo . --ntu <payload dir> --snail <snail dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.consensus.trajectory_pgo import relative

HERE = Path(__file__).resolve().parent


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def stats(errs):
    e = np.array(errs)
    return {"n": int(len(e)), "median_m": round(float(np.median(e)), 2) if len(e) else None, **{f"share_over_{t}m": round(float((e > t).mean()), 3) if len(e) else None for t in (5, 10, 20, 30)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ntu", type=Path, required=True)
    ap.add_argument("--snail", type=Path, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    ae = _load(HERE / "admm_eval.py", "admm_eval")
    se = _load(HERE / "snail_eval.py", "snail_eval")
    ref_T = ae.m.make_ref_transform(ae.m.cpe.pae.tcd.inv._livox_extrinsic(repo))
    S = {n: ae.m.load_session(repo, n) for n in ae.NAMES}
    for M in (64, 128):
        errs = {"same": [], "opposite": []}
        for A in ae.NAMES:
            for B in ae.NAMES:
                if A == B:
                    continue
                z = np.load(a.ntu / f"constraints_points_{M}_{A}__{B}.npz")
                ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
                for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok]):
                    g = ref_T(S[A]["ref_xy"][q], S[A]["ref_yaw"][q], S[B]["ref_xy"][k], S[B]["ref_yaw"][k])
                    errs["opposite" if abs(zz[2]) > np.pi / 2 else "same"].append(float(np.linalg.norm(zz[:2] - g[:2])))
        print(json.dumps({"dataset": "NTU", "M": M, "same": stats(errs["same"]), "opposite": stats(errs["opposite"])}), flush=True)
    SS = {n: se.load(a.snail, n) for n in se.NAMES}
    for M in (64, 128):
        errs = {"same": [], "opposite": []}
        for A in se.NAMES:
            for B in se.NAMES:
                if A == B:
                    continue
                z = np.load(a.snail / f"constraints_{M}_{A}__{B}.npz")
                ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
                ra = np.c_[SS[A]["ref_xy"], SS[A]["ref_yaw"]]
                rb = np.c_[SS[B]["ref_xy"], SS[B]["ref_yaw"]]
                for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok]):
                    g = relative(rb[k], ra[q])
                    errs["opposite" if abs(zz[2]) > np.pi / 2 else "same"].append(float(np.linalg.norm(zz[:2] - g[:2])))
        print(json.dumps({"dataset": "SNAIL", "M": M, "same": stats(errs["same"]), "opposite": stats(errs["opposite"])}), flush=True)


if __name__ == "__main__":
    main()
