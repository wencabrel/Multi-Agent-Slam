"""Phase 6: the common-mode drift (drift shared by all sessions, unobservable to the relative inter-session edges).

Two remedies, measured against the reference positions:
  (1) a zero-mean drift prior on every session's field instead of an anchor session (no external information: the shared drift is split between the sessions);
  (2) sparse absolute position fixes (GNSS-like, sigma 5 m, every D metres of the chosen sessions) with the unknown external frame estimated jointly (no calibration).
Score: XY ATE of the UNION of the sessions after ONE rigid alignment to the reference, on all poses and on poses > 100 m from every fix (held out), the median, and per-session own-alignment ATE.

usage: PYTHONPATH=. python experiments/phase6/absolute_prior_eval.py --repo . --ntu-payload <dir> --snail <dir> [--dataset NTU4DRadLM]
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ensemble_eval", HERE / "ensemble_eval.py")
ee = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ee)

DRIFT = (30.0, 0.2618)
SIGMA_FIX = 5.0


def fixes_of(P, ref, sessions, spacing):
    out = []
    for s in sessions:
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[s][:, :2], axis=0), axis=1))]
        for k in np.unique(np.searchsorted(d, np.arange(0, d[-1], spacing))):
            out.append((s, int(min(k, len(P[s]) - 1)), ref[s][min(k, len(P[s]) - 1)].copy()))
    return out


def score(F, ref, fixes):
    X = [f[:, :2] for f in F]
    R, t = ee.rigid2(np.concatenate(X), np.concatenate(ref))
    E = [np.linalg.norm(x @ R.T + t - r, axis=1) for x, r in zip(X, ref)]
    held = [np.ones(len(e), bool) for e in E]
    for s, k, g in fixes:
        held[s] &= np.linalg.norm(ref[s] - g, axis=1) > 100
    all_e, h_e = np.concatenate(E), np.concatenate([e[m] for e, m in zip(E, held)])
    own = [ee.rmse_align(x, r) for x, r in zip(X, ref)]
    return float(np.sqrt(np.mean(all_e**2))), float(np.median(all_e)), float(np.sqrt(np.mean(h_e**2))), float(np.median(h_e)), own


def run(name, loader):
    names, P, ref, edges, *_ = loader()
    Pb = ee.place_sessions([p.copy() for p in P], edges, min_support=ee.MIN_SUPPORT)
    E = [ee.Edge(e[0], e[1], e[2], e[3], e[4], *ee.INTER) for e in edges]
    odo = ee.odo_of(P)
    cfgs = [("rigid placement (odometry)", None), ("anchor session 0 (current)", dict()), ("zero-mean drift prior (no anchor)", dict(drift_prior=DRIFT))]
    for sess, sp in [((0,), 1000), ((0, 1, 2), 2000), ((0, 1, 2), 1000), ((0, 1, 2), 500)]:
        fx = fixes_of(P, ref, sess, sp)
        cfgs.append((f"+ {len(fx)} fixes ({'+'.join(names[s] for s in sess)}, every {sp} m, sigma {SIGMA_FIX:.0f} m)", dict(drift_prior=DRIFT, absolute=(fx, SIGMA_FIX), _fx=fx)))
    print(f"\n=== {name}: union XY ATE (RMSE / median, m) after one rigid alignment; held out = poses > 100 m from every fix")
    for lab, kw in cfgs:
        if kw is None:
            F, fx = Pb, []
        else:
            fx = kw.pop("_fx", [])
            F = ee.optimise_fields(Pb, odo, E, 50, **kw)
        a, am, h, hm, own = score(F, ref, fx)
        print(f"{lab:78s} all {a:5.1f} / {am:5.1f}   held-out {h:5.1f} / {hm:5.1f}   per-session own ATE {[round(o, 1) for o in own]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ntu-payload", type=Path, required=True)
    ap.add_argument("--snail", type=Path, required=True)
    ap.add_argument("--dataset", choices=["NTU4DRadLM", "SNAIL"], default=None)
    a = ap.parse_args()
    repo = a.repo.resolve()
    for name, loader in {"NTU4DRadLM": lambda: ee.load_ntu(repo, a.ntu_payload), "SNAIL": lambda: ee.load_snail(a.snail, repo)}.items():
        if a.dataset in (None, name):
            run(name, loader)


if __name__ == "__main__":
    main()
