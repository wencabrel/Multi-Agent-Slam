"""Phase 6: fuse the constraints of payload_compare.py (clusters vs raw points at equal bytes) and score ATE.

One inter-session sigma for every edge (1.39 m / 0.91 deg: no reference-calibrated class sigma), odometry sigma 0.141 m / 0.578 deg, drift field with knots every 50
keyframes, graduated Huber (10, 3, 1).  Sessions 2 and 3 are initialised from their best constraint; if a budget yields no constraint between a session and the
placed ones, that session stays in its own frame and is scored as the odometry.
Output: per (method, M): accepted constraints per ordered pair, ATE per session, bytes per keyframe (4 B x M + 360 B ring descriptor).

usage: PYTHONPATH=. python experiments/phase6/payload_compare_fuse.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache> --dir <payload dir> --caps 32 64 128
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields

spec = importlib.util.spec_from_file_location("admm_eval", Path(__file__).resolve().parent / "admm_eval.py")
ae = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ae)
m = ae.m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--caps", type=int, nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["clusters", "points"])
    ap.add_argument("--contrast", type=float, default=3.0, help="accept if the best correlation is >= this many robust sigmas above the 30 candidates (density-invariant)")
    ap.add_argument("--agree", type=int, default=4)
    a = ap.parse_args()
    repo = a.repo.resolve()
    ref_T = m.make_ref_transform(m.cpe.pae.tcd.inv._livox_extrinsic(repo))
    for cap in a.caps:
        for method in a.methods:
            counts, errs = {}, []

            def cons_fn(A, B, method=method, cap=cap, counts=counts):
                f = a.dir / f"constraints_{method}_{cap}_{A}__{B}.npz"
                z = np.load(f)
                ok = (z["contrast"] >= a.contrast) & (z["agree"] >= a.agree)
                counts[f"{A}->{B}"] = int(ok.sum())
                out = [(int(q), int(k), zz, float(s)) for q, k, zz, s, o in zip(z["q"], z["k"], z["z"], z["s"], ok) if o]
                sess = {n: m.load_session(repo, n) for n in (A, B)}
                for q, k, zz, _s in out:                                     # quality of the accepted edges against the reference (analysis only)
                    g = ref_T(sess[A]["ref_xy"][q], sess[A]["ref_yaw"][q], sess[B]["ref_xy"][k], sess[B]["ref_yaw"][k])
                    errs.append(float(np.linalg.norm(zz[:2] - g[:2])))
                return out

            try:
                S, P0, odo, inter = ae.build(repo, a.variant, a.cache, (1.39, 0.91, 1.39, 0.91), (0.141, 0.578), cons_fn=cons_fn)
                P = optimise_fields(P0, odo, inter, 50)
                ate = {n: round(float(m.ate_of(S[n], P[i])), 2) for i, n in enumerate(ae.NAMES)}
            except (ValueError, StopIteration):                                  # no constraint to place a session
                S = {n: m.load_session(repo, n) for n in ae.NAMES}
                ate = {n: round(float(m.ate_of(S[n], S[n]["pose"])), 2) for n in ae.NAMES} | {"note": "no constraint to place a session: odometry"}
            print(json.dumps({"method": method, "M_per_keyframe": cap, "bytes_per_keyframe": 4 * cap + 360, "accepted_constraints": counts, "total_edges": int(sum(counts.values())), "edge_error_m_median": round(float(np.median(errs)), 2) if errs else None, "edge_error_share_over_10m": round(float(np.mean(np.array(errs) > 10)), 3) if errs else None, "contrast_min": a.contrast, "ate_m": ate}), flush=True)


if __name__ == "__main__":
    main()
