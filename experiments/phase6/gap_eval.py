"""Phase 6: do data gaps limit the fusion?  Treat every continuous stretch of a session as its own session (core.consensus.segments) and compare with the unsplit fusion.

NTU keyframe gaps > GAP_S seconds (loop1: 19 s at keyframe 228, loop2: 36 s at keyframe 392).  Reported per session (reference only): ATE 3D / horizontal / vertical after the
horizontal fusion and after the vertical (ground-height) correction, unsplit vs split.

usage: PYTHONPATH=. python experiments/phase6/gap_eval.py --repo . --cache <w7cache> --pts <ptsets> [--gap 8]
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.segments import merge
from core.consensus.vertical import fuse_vertical, ground_height

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("vertical_eval", HERE / "vertical_eval.py")
ve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ve)
ae = ve.ae


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pts", type=Path, required=True)
    ap.add_argument("--gap", type=float, default=8.0)
    a = ap.parse_args()
    repo = a.repo.resolve()
    Pz = {n: dict(np.load(a.pts / f"pts_ntu_{n}_oculii.npz")) for n in ae.NAMES}
    H = {n: ground_height(Pz[n]["pts"], Pz[n]["cnt"], Pz[n]["R"], Pz[n]["p"]) for n in ae.NAMES}
    print("ATE 3D / horizontal / vertical (m): after horizontal fusion -> after vertical correction")
    for label, gap in (("unsplit", None), (f"split at gaps > {a.gap:g} s", a.gap)):
        r = ae.build(repo, "az30_rio_win150c100_ctrS", a.cache, (1.39, 0.91, 1.39, 0.91), (0.141, 0.578), gap_thresh=gap)
        S, P, odo, inter = r[:4]
        seg_map = r[4] if gap else [(i, 0, len(P[i])) for i in range(len(P))]
        F, keep = optimise_fields(P, odo, inter, 50, return_weights=True)
        Hs = [H[ae.NAMES[s]][a_:b_] for (s, a_, b_) in seg_map]
        C = fuse_vertical([len(p) for p in P], Hs, [(e.pa, e.ia, e.pb, e.ib) for e, k in zip(inter, keep) if k], spacing=50)
        sizes = [len(S[n]["pose"]) for n in ae.NAMES]
        Fm = merge(F, seg_map, sizes)
        Cm = merge([c[:, None] for c in C], seg_map, sizes)
        print(f"{label}: {len(P)} sessions in the graph, {len(inter)} edges, {int(keep.sum())} kept")
        for i, n in enumerate(ae.NAMES):
            f, b = ve.comps(S[n], Fm[i]), ve.comps(S[n], Fm[i], Cm[i][:, 0])
            print(f"   {n}: {f[0]:.1f}/{f[1]:.1f}/{f[2]:.1f}  ->  {b[0]:.1f}/{b[1]:.1f}/{b[2]:.1f}")


if __name__ == "__main__":
    main()
