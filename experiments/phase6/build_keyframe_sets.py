"""Phase 6: per-keyframe persistent-cluster sets with descriptors (no window duplication), saved for the matching evaluation.

For every prototype keyframe i: the persistent clusters of the centred window i-2..i+2 in keyframe i's frame (as in centered_place_eval.build_centered),
their centroids, persistence, member count, and the frozen-encoder and trained-head descriptors (point-weighted mean of the member points' cluster
descriptors, L2-normalised), plus the odometry pose.  One npz per session.

usage: PYTHONPATH=. python experiments/phase6/build_keyframe_sets.py --repo . --out <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

from core.descriptors import ClusterDescriptor
from core.radar.cluster_encoder import ClusterAwareEncoder

spec = importlib.util.spec_from_file_location("centered_place_eval", Path(__file__).resolve().parents[1] / "phase5/centered_place_eval.py")
cpe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpe)
lde = cpe.lde


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo, dev = a.repo.resolve(), "cuda"
    a.out.mkdir(parents=True, exist_ok=True)
    rfe = lde._load_rfe(repo)
    enc = ClusterAwareEncoder().to(dev).eval()
    enc.load_state_dict(torch.load(repo / "outputs/front_end/runs/ntu_icp_full/last.pt", map_location=dev, weights_only=True)["enc"])
    new = ClusterDescriptor().to(dev).eval()
    new.load_state_dict(torch.load(repo / "outputs/phase5/descriptor/cluster_run/best.pt", map_location=dev, weights_only=True)["head"])
    for s in lde.SESSIONS:
        S = cpe.build_centered(repo, rfe, enc, {"FROZEN": None, "NEW": new}, dev, s)
        off = np.cumsum([0] + [len(c) for c in S["cent"]])
        np.savez(a.out / f"kf_{s}.npz", cent=np.concatenate(S["cent"]), pers=np.concatenate(S["pers"]), nmem=np.concatenate(S["nmem"]), off=off, R=S["R"], p=S["p"],
                 frozen=np.concatenate(S["desc"]["FROZEN"]).astype(np.float16), new=np.concatenate(S["desc"]["NEW"]).astype(np.float16))
        print("saved", s, flush=True)


if __name__ == "__main__":
    main()
