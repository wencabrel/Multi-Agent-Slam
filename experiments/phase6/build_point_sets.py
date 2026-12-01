"""Phase 6: raw-point payload sets for the equal-bytes comparison with the persistent clusters.

For every prototype keyframe i the raw points (the same 256-point frames the clusters are built from, duplicates removed, cluster membership ignored) of the frames
of keyframes i-2 .. i+2 -- the window the persistent clusters of keyframe i cover -- are carried into keyframe i's frame with the odometry poses, shuffled once and
stored (MAXP per keyframe; a smaller budget M takes the first M, so budgets are nested).

usage: PYTHONPATH=. python experiments/phase6/build_point_sets.py --repo . --out <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("centered_place_eval", Path(__file__).resolve().parents[1] / "phase5/centered_place_eval.py")
cpe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpe)
lde = cpe.lde
MAXP = 512


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0, help="seed of the random point subsets (replicates)")
    a = ap.parse_args()
    repo = a.repo.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    rfe = lde._load_rfe(repo)
    for s in lde.SESSIONS:
        tr = s.split("_")[1]
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{tr}_oculii_ro.npz")
        R_all, p_all, tp = z["R"], z["p"], z["t"]
        d = rfe.load_cache(repo, tr)
        t2 = d["t"]
        j = np.clip(np.searchsorted(tp, t2), 0, len(tp) - 1)
        matched = np.abs(tp[j] - t2) < 1e-3
        kf = lde.proto_keyframes(p_all)
        n = len(kf)
        bounds = np.r_[tp[kf], tp[-1] + 1e-3]
        lo, hi = np.searchsorted(t2, bounds[:-1]), np.searchsorted(t2, bounds[1:])
        out = np.zeros((n, MAXP, 3), np.float32)
        cnt = np.zeros(n, np.int32)
        rng = np.random.default_rng(a.seed)
        for i in range(n):
            Ra, pa = R_all[kf[i]], p_all[kf[i]]
            P = []
            for ki in range(max(0, i - 2), min(n, i + 3)):
                for f in range(lo[ki], hi[ki]):
                    if not matched[f]:
                        continue
                    ok = ~d["is_dup"][f]
                    pts = d["points"][f][ok][:, :3]
                    P.append(((pts @ R_all[j[f]].T + p_all[j[f]]) - pa) @ Ra)
            P = np.concatenate(P) if P else np.zeros((0, 3))
            P = P[rng.permutation(len(P))][:MAXP]
            out[i, : len(P)] = P
            cnt[i] = len(P)
        np.savez(a.out / f"pts_{s}.npz", pts=out, cnt=cnt, R=R_all[kf], p=p_all[kf])
        print("saved", s, n, "median points per keyframe window", int(np.median(cnt)), flush=True)


if __name__ == "__main__":
    main()
