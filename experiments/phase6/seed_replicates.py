"""Phase 6: spread of the SNAIL fusion result over replicate seeds of the random point subsets (the headline numbers had been single runs).

Each seed directory (snail_build.py --seed S, then snail_eval.py --stage constraints for the nine pairs) is fused with snail_eval.py --stage fuse (--intra, contrast >= 3, M = 128,
single sigma, GNC, drift field); the XY ATE per session of the odometry and the fused trajectories is collected.  Reports mean +- standard deviation (n = number of seeds), min and
max, and the relative reduction per seed.  The point subsets, the ring retrieval, the 30 candidates and the acceptance depend on the seed; the odometry does not.

usage: PYTHONPATH=. python experiments/phase6/seed_replicates.py --repo . --dirs <dir0> <dir1> ...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--dirs", type=Path, nargs="+", required=True)
    a = ap.parse_args()
    rows = []
    for d in a.dirs:
        r = subprocess.run([sys.executable, str(a.repo / "experiments/phase6/snail_eval.py"), "--stage", "fuse", "--repo", str(a.repo), "--data", str(d), "--out", str(d), "--M", "128", "--contrast", "3", "--intra"],
                           capture_output=True, text=True, env={"PYTHONPATH": str(a.repo), "PYTHONNOUSERSITE": "1", "PATH": "/usr/bin:/bin"})
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if not line:
            print("FAILED", d, r.stderr[-300:])
            continue
        j = json.loads(line[-1])
        rows.append(j)
        print(d.name, "edges", j["total_edges"], "odometry", j["ate_xy_m_odometry"], "fused", j["ate_xy_m_fused"], flush=True)
    names = list(rows[0]["ate_xy_m_odometry"])
    print(f"\nXY ATE over {len(rows)} seeds (m): odometry -> fused (mean +- sd [min, max]), reduction")
    for n in names:
        o = np.array([r["ate_xy_m_odometry"][n] for r in rows])
        f = np.array([r["ate_xy_m_fused"][n] for r in rows])
        red = 100 * (1 - f / o)
        print(f"  {n}: {o.mean():.2f} -> {f.mean():.2f} +- {f.std(ddof=1) if len(f) > 1 else 0:.2f} [{f.min():.2f}, {f.max():.2f}]  reduction {red.mean():.1f} % +- {red.std(ddof=1) if len(f) > 1 else 0:.1f} (min {red.min():.1f} %)")
    e = np.array([r["total_edges"] for r in rows])
    print(f"  accepted edges per seed: {e.tolist()}")


if __name__ == "__main__":
    main()
