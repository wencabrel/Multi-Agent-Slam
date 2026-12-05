"""Phase 7, review condition 3 (maps): uncertainty of the local-map scores by a block bootstrap over route segments.

Per sequence: the radar map of the +-60 s around each of 100 frames at FIXED fractions of the run (5 % .. 95 %), placed with each odometry version (outputs/phase65/rio_<seq>_<tag>.npz), scored against
the LiDAR reference structure exactly as experiments/phase7/figure_real_frame.metrics does (precision / recall / F at 1 m, recall where the oracle map is within 12 m, chance precision = the map shifted 6 m).
The 100 frames are grouped into BLOCK_S-second route segments; B draws of segments with replacement; mean F (and precision, recall) per draw.  Paired differences use the same draws.
Fixed before running: BLOCK_S = 30 s, B = 2000, percentile intervals, seed 0.  One static-point cache per sequence (the Doppler inliers), shared by all versions (only the poses differ).

usage (torch env, repo root): PYTHONPATH=. python experiments/phase7/heading_selection/scripts/bootstrap_mapf.py --seq building1 --versions original=ahrs_free always=always now=gyrobias --pairs now:original now:always --out outputs/phase7/heading_selection/results/bootstrap_mapf_building1.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[4]
_s = importlib.util.spec_from_file_location("frf", REPO / "experiments/phase7/figure_real_frame.py")
frf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(frf)
rio, kd = frf.rio, frf.kd

BLOCK_S, B, SEED, N_FRAMES = 30.0, 2000, 0, 100


def static_cache(seq: str) -> dict:
    radar = np.load(REPO / f"data/super4dr_bag/{seq}/radar.npz")
    static = []
    rio.ego_velocities_prior(radar, static)
    return {"pts": np.concatenate([np.c_[s, np.zeros((len(s), 2))] for s in static]).astype(np.float32), "offsets": np.r_[0, np.cumsum([len(s) for s in static])]}


def per_frame(seq: str, versions: dict[str, str]) -> tuple[np.ndarray, dict]:
    ref = kd.lidar_structure(REPO, seq, None)
    tree = cKDTree(ref)
    cache = static_cache(seq)
    runs = {lab: frf.Run(seq, cache, tag, None) for lab, tag in versions.items()}
    first = next(iter(runs.values()))
    n = len(first.t)
    frames = np.linspace(0.05 * n, 0.95 * n, N_FRAMES).astype(int)
    t_used, vals = [], {lab: [] for lab in versions}
    for f in frames:
        cov = first.oracle(f)                                                    # the oracle map is the same for every version (reference poses, same points)
        c = first.refp[f, :2]
        m = {lab: frf.metrics(r.aligned(f), c, ref, tree, cov) for lab, r in runs.items()}
        if any(v is None for v in m.values()) or any(not np.isfinite(v[1.0][2]) for v in m.values()):
            continue                                                             # a frame is kept only if every version can be scored there (paired)
        t_used.append(first.t[f])
        for lab in versions:
            vals[lab].append((m[lab][1.0][0], m[lab][1.0][1], m[lab][1.0][2], m[lab]["chance"]))
    return np.array(t_used), {lab: np.array(v) for lab, v in vals.items()}


def bootstrap(seq: str, versions: dict[str, str], pairs, rng) -> dict:
    t, vals = per_frame(seq, versions)
    blk = ((t - t[0]) // BLOCK_S).astype(int)
    ids = np.unique(blk)
    members = [np.nonzero(blk == b)[0] for b in ids]
    nb = len(members)
    draws = rng.integers(0, nb, size=(B, nb))
    idx = [np.concatenate([members[j] for j in d]) for d in draws]
    out = {"sequence": seq, "frames_scored": int(len(t)), "blocks": nb, "versions": {}, "pairs": {}}
    boot = {}
    for lab, v in vals.items():
        boot[lab] = np.array([v[i, 2].mean() for i in idx])
        lo, hi = np.percentile(boot[lab], [2.5, 97.5])
        out["versions"][lab] = {"precision": round(float(v[:, 0].mean()), 3), "recall": round(float(v[:, 1].mean()), 3), "F": round(float(v[:, 2].mean()), 3),
                                "F_ci95": [round(float(lo), 3), round(float(hi), 3)], "chance_precision": round(float(v[:, 3].mean()), 3)}
    for a, b in pairs:
        d = boot[a] - boot[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        point = float(vals[a][:, 2].mean() - vals[b][:, 2].mean())
        verdict = "identical" if max(abs(lo), abs(hi)) < 1e-9 else ("better" if lo > 0 else ("worse" if hi < 0 else "unresolved"))    # F: higher is better
        out["pairs"][f"{a} - {b}"] = {"diff_F": round(point, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)], "verdict": verdict}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--versions", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    versions = dict(v.split("=", 1) for v in a.versions)
    pairs = [tuple(p.split(":", 1)) for p in a.pairs]
    rng = np.random.default_rng(SEED)
    res = {}
    for seq in a.seq:
        r = bootstrap(seq, versions, pairs, rng)
        res[seq] = r
        print(f"{seq} ({r['frames_scored']} frames, {r['blocks']} blocks): " + " | ".join(f"{lab} F {v['F']:.3f} [{v['F_ci95'][0]:.3f}, {v['F_ci95'][1]:.3f}]" for lab, v in r["versions"].items()), flush=True)
        for k, v in r["pairs"].items():
            print(f"   {k:16s} F {v['diff_F']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] -> {v['verdict']}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
