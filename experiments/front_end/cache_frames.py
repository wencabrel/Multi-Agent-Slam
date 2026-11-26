"""Phase 2 training data: preprocess every radar frame of an NTU4DRadLM trajectory once.

Runs core/radar/preprocess.py (paper §V-B1: height filter, DBSCAN 1.5 m / 5, plain FPS to N=256,
FPS-duplicate padding) per frame and stores the result, so training never reads bags. Frames that
fail preprocessing (too few points or < 2 clusters) are kept with ok = False; clips never span them.
FPS start is seeded by the frame index (deterministic).

Output: outputs/front_end/cache/ntu_<traj>.npz
  points [F, N, 5] float32, cluster_ids [F, N] int16, is_dup [F, N] bool, n_clusters [F] int16,
  t [F] float64 (header stamps), ok [F] bool

usage: python experiments/front_end/cache_frames.py --repo . --traj loop2 [loop3 ...]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from core.pipeline.datasets.ntu4dradlm import NTU4DRadLMLoader
from core.radar.preprocess import (
    InsufficientClustersError,
    InsufficientPointsError,
    preprocess_radar_frame,
)

N = 256


def cache(repo: Path, traj: str) -> dict:
    loader = NTU4DRadLMLoader(repo / "data/ntu4dradlm", traj)
    P, C, D, K, T, OK = [], [], [], [], [], []
    fails = {"points": 0, "clusters": 0}
    t0 = time.time()
    for i, fr in enumerate(loader):
        T.append(fr.timestamp)
        try:
            o = preprocess_radar_frame(
                torch.from_numpy(fr.points), "ntu4dradlm", N, torch.Generator().manual_seed(i)
            )
            P.append(o.points.numpy())
            C.append(o.cluster_ids.numpy().astype(np.int16))
            D.append(o.is_duplicate.numpy())
            K.append(o.n_clusters)
            OK.append(True)
        except (InsufficientPointsError, InsufficientClustersError) as e:
            fails["points" if isinstance(e, InsufficientPointsError) else "clusters"] += 1
            P.append(np.zeros((N, 5), np.float32))
            C.append(np.zeros(N, np.int16))
            D.append(np.ones(N, bool))
            K.append(0)
            OK.append(False)
    out = repo / "outputs/front_end/cache"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"ntu_{traj}.npz",
        points=np.stack(P), cluster_ids=np.stack(C), is_dup=np.stack(D),
        n_clusters=np.array(K, np.int16), t=np.array(T), ok=np.array(OK),
    )  # fmt: skip
    return dict(traj=traj, frames=len(T), ok=int(sum(OK)), fails=fails, s=round(time.time() - t0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--traj", nargs="+", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    for tr in a.traj:
        print(json.dumps(cache(a.repo.resolve(), tr)), flush=True)


if __name__ == "__main__":
    main()
