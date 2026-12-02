"""Phase 3, multi-session: the keyframe poses of the three NTU loop sessions in the conditions the Gaussian map is compared under.

  odometry : each session in its own odometry frame (not comparable across sessions),
  naive    : sessions placed by the consensus rigid placement (cross-session edges), no drift correction, z uncorrected,
  fused    : the validated Phase 6 pipeline: cross-session + within-session edges, drift field (GNC-TLS, field prior) and the ground-height vertical correction.

Repeats experiments/phase6/intra_fuse_eval.py (cross + within-session closures) and prints the same per-session ATE (reference only) as a check that the poses are the validated ones.
Saves keyframe arrays for ms_gaussians.py: P0 (odometry x, y, yaw), PB (placed), F (fused), C (vertical z correction), keyframe times.

usage: PYTHONPATH=. python experiments/phase3/ms_poses.py --repo . --payload <dir> --pts <ptsets> --cache <w7cache> --out outputs/phase3/ms/poses.npz
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.placement import MIN_SUPPORT, place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.vertical import fuse_vertical, ground_height

HERE = Path(__file__).resolve().parents[1] / "phase6"
spec = importlib.util.spec_from_file_location("vertical_eval", HERE / "vertical_eval.py")
ve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ve)
ae = ve.ae
INTER = (1.39, np.radians(0.91))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--payload", type=Path, required=True)
    ap.add_argument("--pts", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--M", type=int, default=128)
    a = ap.parse_args()
    repo = a.repo.resolve()

    def cons_fn(A, B):
        z = np.load(a.payload / f"constraints_points_{a.M}_{A}__{B}.npz")
        ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
        return [(int(q), int(k), zz, float(s)) for q, k, zz, s, o in zip(z["q"], z["k"], z["z"], z["s"], ok) if o]

    S, P, odo, cross = ae.build(repo, "az30_rio_win150c100_ctrS", a.cache, (1.39, 0.91, 1.39, 0.91), (0.141, 0.578), cons_fn=cons_fn)
    intra = []
    for i, n in enumerate(ae.NAMES):
        z = np.load(a.payload / f"constraints_points_{a.M}_{n}__{n}.npz")
        ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
        intra += [Edge(i, int(k), i, int(q), zz, *INTER) for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok])]
    edges = cross + intra
    Pz = [dict(np.load(a.pts / f"pts_ntu_{n}_oculii.npz")) for n in ae.NAMES]
    H = [ground_height(p["pts"], p["cnt"], p["R"], p["p"]) for p in Pz]
    F, keep = optimise_fields(P, odo, edges, 50, return_weights=True)
    C = fuse_vertical([len(p) for p in P], H, [(x.pa, x.ia, x.pb, x.ib) for x, k in zip(edges, keep) if k], spacing=50)
    print(f"{len(edges)} edges, {int(keep.sum())} kept; per-session ATE 3D / horizontal / vertical (m), reference only:")
    out = {}
    for i, n in enumerate(ae.NAMES):
        o = ve.comps(S[n], P[i])
        b = ve.comps(S[n], F[i], C[i])
        print(f"   {n}: placed {o[0]:.1f}/{o[1]:.1f}/{o[2]:.1f} -> fused+vertical {b[0]:.1f}/{b[1]:.1f}/{b[2]:.1f}")
        out[f"P0_{n}"], out[f"PB_{n}"], out[f"F_{n}"], out[f"C_{n}"], out[f"t_{n}"] = S[n]["pose"], np.asarray(P[i]), np.asarray(F[i]), np.asarray(C[i]), S[n]["t"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
