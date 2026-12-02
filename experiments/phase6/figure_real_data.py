"""Phase 6 figure on real data: whole-session fusion on NTU4DRadLM and SNAIL.

Rows 1-2: XY trajectories of all sessions with ONE rigid alignment to the reference, rigid placement (odometry) vs fused, error colour on the fused one.
Row 3: the static radar points of two sessions around a place the sessions share, before / after the fusion (same window).
Row 4: the agent-length sweep (union ATE reduction vs chunk length, 12 held-out chunkings per K).

usage: PYTHONPATH=. python experiments/phase6/figure_real_data.py --repo . --ntu-payload <dir> --snail <dir> --out fig.png
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ensemble_eval", HERE / "ensemble_eval.py")
ee = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ee)

COL = ["#1f77b4", "#d95f02", "#1b9e77"]
# agent-length sweep (committed evidence table, seeds 400-411): K -> (NTU reduction %, SNAIL reduction %); length ~ session length / K
SWEEP = {2: (52.4, 15.3), 3: (33.3, 17.9), 4: (-5.2, 3.2), 5: (8.0, 1.8), 6: (-2.4, 1.0), 8: (-21.0, -0.2), 10: (-1.6, -0.5)}
SESSION_KM = {"NTU": 5.3, "SNAIL": 4.5}


def fuse(P, edges):
    Pb = ee.place_sessions([p.copy() for p in P], edges, min_support=ee.MIN_SUPPORT)
    Pb = Pb[0] if isinstance(Pb, tuple) else Pb
    E = [ee.Edge(e[0], e[1], e[2], e[3], e[4], *ee.INTER) for e in edges]
    F = ee.optimise_fields(Pb, ee.odo_of(P), E, 50)
    return Pb, F


def aligned(sets, refs):
    R, t = ee.rigid2(np.concatenate([s[:, :2] for s in sets]), np.concatenate(refs))
    return [s[:, :2] @ R.T + t for s in sets], R, t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ntu-payload", type=Path, required=True)
    ap.add_argument("--snail", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    loaders = {"NTU4DRadLM": lambda: ee.load_ntu(repo, a.ntu_payload), "SNAIL": lambda: ee.load_snail(a.snail, repo)}

    fig = plt.figure(figsize=(15, 17))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.8], hspace=0.28, wspace=0.18)
    for r, (name, loader) in enumerate(loaders.items()):
        names, P, ref, edges, tkf, caches = loader()
        Pb, F = fuse(P, edges)
        base, R, t = aligned(Pb, ref)
        fused, Ru, tu = aligned(F, ref)                 # the fused trajectories get their OWN rigid alignment (using the base transform inflated their error)
        rmse = lambda X: float(np.sqrt(np.mean(np.sum((np.concatenate(X) - np.concatenate(ref)) ** 2, axis=1))))
        print(f"{name}: union XY ATE (one rigid alignment) rigid placement {rmse(base):.1f} m -> fused {rmse(fused):.1f} m", flush=True)
        mu = np.concatenate(ref).mean(0)
        lim = np.concatenate(ref) - mu
        pad = 0.04 * np.ptp(lim, axis=0).max()
        xl, yl = (lim[:, 0].min() - pad, lim[:, 0].max() + pad), (lim[:, 1].min() - pad, lim[:, 1].max() + pad)
        for c, (title, X) in enumerate([("rigid placement (odometry + consensus placement)", base), ("fused (drift fields + robust edges)", fused)]):
            ax = fig.add_subplot(gs[r, c])
            for s, rf in enumerate(ref):
                ax.plot(rf[:, 0] - mu[0], rf[:, 1] - mu[1], color="0.75", lw=3.5, zorder=1, label="reference" if s == 0 else None)
            for s, x in enumerate(X):
                e = np.linalg.norm(x - ref[s], axis=1)
                ax.plot(x[:, 0] - mu[0], x[:, 1] - mu[1], color=COL[s % 3], lw=1.3, zorder=2, label=f"{names[s]}")
            ax.set_xlim(*xl), ax.set_ylim(*yl), ax.set_aspect("equal")
            ax.set_title(f"{name}: {title}\nunion XY ATE {rmse(X):.1f} m", fontsize=10)
            if c == 0:
                ax.legend(fontsize=7, loc="best")
        ax = fig.add_subplot(gs[r, 2])
        for k, (lab, X) in enumerate([("rigid placement", base), ("fused", fused)]):
            ax.hist(np.concatenate([np.linalg.norm(x - rf, axis=1) for x, rf in zip(X, ref)]), bins=np.linspace(0, 60, 61), alpha=0.55, label=f"{lab} (median {np.median(np.concatenate([np.linalg.norm(x - rf, axis=1) for x, rf in zip(X, ref)])):.1f} m)")
        ax.set_xlabel("position error to the reference (m)"), ax.set_ylabel("poses"), ax.legend(fontsize=8)
        ax.set_title(f"{name}: error distribution", fontsize=10)

        # map overlay around an accepted cross-session edge
        cross = [e for e in edges if e[0] != e[2]]
        cl = [ee.cloud(c, np.random.default_rng(0)) for c in caches]
        i0 = cross[len(cross) // 2]
        sa, sb = i0[2], i0[0]
        centre = fused[sa][i0[3]]
        ax = fig.add_subplot(gs[2, r])
        pts = []
        for s in (sa, sb):
            pts.append((s, ee.chunk_points(cl[s], tkf[s], P[s], Pb[s]), ee.chunk_points(cl[s], tkf[s], P[s], F[s])))
        half = 120.0
        for s, b, f in pts:
            Rb = b @ R.T + t
            Rf = f @ Ru.T + tu
            for (X, off, lab) in [(Rb, -half * 1.05, "before"), (Rf, half * 1.05, "after")]:
                m = (np.abs(X[:, 0] - centre[0]) < half) & (np.abs(X[:, 1] - centre[1]) < half)
                ax.scatter(X[m, 0] - centre[0] + off, X[m, 1] - centre[1], s=0.6, color=COL[s % 3], alpha=0.5, label=names[s] if lab == "before" else None, rasterized=True)
        ax.set_aspect("equal"), ax.set_xlim(-2.3 * half, 2.3 * half), ax.set_ylim(-half, half)
        ax.set_title(f"{name}: static points of {names[sa]} and {names[sb]} in a 240 m window\nleft: before fusion, right: after fusion", fontsize=10)
        ax.legend(fontsize=7, markerscale=8, loc="lower center", ncol=2)

    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    ax.text(0, 0.5, "Static radar points, odometry frames.\nBefore: sessions placed rigidly.\nAfter: drift-field correction.\nA place is mapped correctly when\nthe two sessions' points coincide\n(one thin structure, not two).", fontsize=10, va="center")

    ax = fig.add_subplot(gs[3, :])
    for j, (nm, col) in enumerate([("NTU", "#d95f02"), ("SNAIL", "#1f77b4")]):
        ks = sorted(SWEEP)
        ax.plot([SESSION_KM[nm] / k for k in ks], [SWEEP[k][j] for k in ks], "o-", color=col, label=f"{nm} (12 held-out chunkings per length)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log"), ax.set_xlabel("agent (chunk) length, km, ~ session length / K"), ax.set_ylabel("union ATE reduction (%)")
    ax.set_title("Independent short agents: benefit versus agent length", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("4D-Super Phase 6 on real data: robust, calibration-free decentralised fusion", fontsize=13, y=0.92)
    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
