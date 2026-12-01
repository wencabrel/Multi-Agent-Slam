"""Phase 6: spread of the NTU fusion result over replicate seeds of the random point subsets (the NTU analogue of seed_replicates.py).

Each seed (build_point_sets.py --seed S -> payload_compare.py pairs 0-5 (points, M = 128) + intra_constraints.py -> intra_fuse_eval.py) wrote a log; this reads the final block
('cross-session + within-session closures') of each log: per session the 3-D / horizontal / vertical ATE after the vertical correction.  NTU's candidate retrieval uses the learned ring
distances, which do not depend on the seed: the replicates vary the point subsets (windows) and the verification, not the retrieval.

usage: python experiments/phase6/ntu_seed_replicates.py <log0> <log1> ...
"""

from __future__ import annotations

import re
import sys

import numpy as np


def final_block(path):
    txt = open(path).read()
    blk = txt[txt.rindex("cross-session + within-session closures"):]
    rows = {}
    for n in ("loop1", "loop2", "loop3"):
        m = re.search(rf"{n}: [\d./]+  ->  ([\d.]+)/([\d.]+)/([\d.]+)", blk)
        rows[n] = tuple(float(x) for x in m.groups())
    return rows


def main() -> None:
    R = [final_block(p) for p in sys.argv[1:]]
    print(f"NTU, {len(R)} seeds: final 3-D / horizontal / vertical ATE (m) after the vertical correction, cross-session + within-session edges (mean +- sd [min, max])")
    for n in ("loop1", "loop2", "loop3"):
        a = np.array([r[n] for r in R])
        sd = a.std(axis=0, ddof=1)
        print(f"  {n}: 3-D {a[:, 0].mean():.2f} +- {sd[0]:.2f} [{a[:, 0].min():.1f}, {a[:, 0].max():.1f}]   horizontal {a[:, 1].mean():.2f} +- {sd[1]:.2f}   vertical {a[:, 2].mean():.2f} +- {sd[2]:.2f}")
    print("  per seed 3-D:", [[r[n][0] for n in ("loop1", "loop2", "loop3")] for r in R])


if __name__ == "__main__":
    main()
