"""Phase 7, review condition 3: uncertainty of the trajectory-error tables (block bootstrap over route segments).

For every sequence and odometry version (outputs/phase65/rio_<seq>_<tag>.npz), against the reference used for scoring (outputs/phase65/ref_<seq>.npz):
  * one rigid alignment of the whole run (2-D Umeyama, horizontal; 3-D for the 3-D column), computed ONCE on the full run (not refitted per bootstrap draw: the intervals cover the
    variation over route segments, not the alignment's own uncertainty);
  * per-frame aligned error; the run is cut into BLOCK_S-second segments; B draws of as many segments, with replacement; ATE (RMSE) on every draw;
  * paired differences between versions use the SAME draws, so a difference is resolved when its 95 % interval excludes 0.
Fixed before running: BLOCK_S = 30 s, B = 2000, percentile intervals, seed 0.

usage (repo root): PYTHONPATH=. python experiments/phase7/heading_selection/scripts/bootstrap_ate.py --seq canteen ... --versions original=ahrs_free always=always now=gyrobias [--pairs now:original now:always] [--out outputs/phase7/heading_selection/results/bootstrap_ate.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
_s = importlib.util.spec_from_file_location("rio", REPO / "experiments/phase65/radar_inertial_odometry.py")
rio = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rio)

BLOCK_S, B, SEED = 30.0, 2000, 0


def aligned_sq_err(est: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """per-frame squared error after one rigid (rotation + translation, no scale) alignment of est onto ref"""
    ce, cr = est.mean(0), ref.mean(0)
    U, _, Vt = np.linalg.svd((est - ce).T @ (ref - cr))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return ((est @ R.T + (cr - R @ ce) - ref) ** 2).sum(1)


def bootstrap_sequence(seq: str, versions: dict[str, str], pairs: list[tuple[str, str]], rng: np.random.Generator) -> dict:
    sq = {}
    t_ok = None
    for lab, tag in versions.items():
        z = np.load(REPO / f"outputs/phase65/rio_{seq}_{tag}.npz")
        ref = rio.reference_at(REPO, seq, z["t"])
        ok = np.isfinite(ref[:, 0, 0])
        if t_ok is None:
            t_ok = z["t"][ok]
        elif len(z["t"][ok]) != len(t_ok) or not np.allclose(z["t"][ok], t_ok):
            raise ValueError(f"{seq}: version {lab} has different frame stamps")
        p, q = z["T"][ok, :3, 3], ref[ok, :3, 3]
        sq[lab] = {"h": aligned_sq_err(p[:, :2], q[:, :2]), "3d": aligned_sq_err(p, q)}
    blk = ((t_ok - t_ok[0]) // BLOCK_S).astype(int)
    nb = int(blk.max()) + 1
    members = [np.nonzero(blk == b)[0] for b in range(nb)]
    draws = rng.integers(0, nb, size=(B, nb))
    out = {"sequence": seq, "frames": int(len(t_ok)), "blocks": nb, "versions": {}, "pairs": {}}

    def rmse_draws(e):
        s = np.array([[e[members[b]].sum() for b in range(nb)]])[0]            # per-block sums
        c = np.array([len(m) for m in members])
        return np.sqrt(s[draws].sum(1) / c[draws].sum(1))

    boot = {}
    for lab in versions:
        for dim in ("h", "3d"):
            boot[(lab, dim)] = rmse_draws(sq[lab][dim])
            point = float(np.sqrt(sq[lab][dim].mean()))
            lo, hi = np.percentile(boot[(lab, dim)], [2.5, 97.5])
            out["versions"].setdefault(lab, {})[dim] = {"ate_m": round(point, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}
    for a, b in pairs:
        for dim in ("h", "3d"):
            d = boot[(a, dim)] - boot[(b, dim)]
            point = out["versions"][a][dim]["ate_m"] - out["versions"][b][dim]["ate_m"]
            lo, hi = np.percentile(d, [2.5, 97.5])
            if max(abs(lo), abs(hi)) < 1e-6:
                verdict = "identical"                                                # the same trajectory (floating-point noise only), not a difference
            else:
                verdict = "better" if hi < 0 else ("worse" if lo > 0 else "unresolved")
            out["pairs"].setdefault(f"{a} - {b}", {})[dim] = {"diff_m": round(point, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)], "verdict": verdict}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--versions", nargs="+", required=True, help="label=tag, the file outputs/phase65/rio_<seq>_<tag>.npz")
    ap.add_argument("--pairs", nargs="*", default=[], help="a:b, the paired difference a - b (negative = a has the smaller error)")
    ap.add_argument("--out", type=Path, default=REPO / "outputs/phase7/heading_selection/results/bootstrap_ate.json")
    a = ap.parse_args()
    versions = dict(v.split("=", 1) for v in a.versions)
    pairs = [tuple(p.split(":", 1)) for p in a.pairs]
    rng = np.random.default_rng(SEED)
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for seq in a.seq:
        r = bootstrap_sequence(seq, versions, pairs, rng)
        res[seq] = r
        line = f"{seq:14s} ({r['blocks']:3d} blocks) " + " | ".join(f"{lab} {v['h']['ate_m']:7.2f} [{v['h']['ci95'][0]:.2f}, {v['h']['ci95'][1]:.2f}]" for lab, v in r["versions"].items())
        print(line, flush=True)
        for k, v in r["pairs"].items():
            print(f"{'':14s}   {k:22s} horizontal {v['h']['diff_m']:+8.2f} m [{v['h']['ci95'][0]:+.2f}, {v['h']['ci95'][1]:+.2f}] -> {v['h']['verdict']}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
