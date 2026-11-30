"""Fuse place-distance matrices of one variant: each matrix is divided by its own median, then averaged (no weights, no tuning).

Writes the fused matrix into the same dist_<q>__<d>.npz files under a new key.  Pre-declared fusion for the centred-window place descriptors
(experiments/phase5/centered_place_eval.py): FUSED_W7 = mean(FROZEN_RING_W7, NEW_RING_W7), the frozen encoder carrying the viewing-side-robust part and
the trained head the same-direction part.

usage: python experiments/phase5/fuse_place_distances.py --repo . --variant az30_rio_win150c100_ctrS --name FUSED_W7 --of FROZEN_RING_W7 NEW_RING_W7
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--variant", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--of", nargs="+", required=True)
a = ap.parse_args()
d = a.repo.resolve() / "outputs/p5_snail/variants" / a.variant
for f in sorted(d.glob("dist_*__*.npz")):
    z = dict(np.load(f))
    z[a.name] = np.mean([z[m] / np.median(z[m]) for m in a.of], axis=0).astype(np.float32)
    np.savez_compressed(f, **z)
    print(f.name, "->", a.name)
