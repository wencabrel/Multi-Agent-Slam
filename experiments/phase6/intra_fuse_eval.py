"""Phase 6: add the within-session closures (intra_constraints.py) to the cross-session fusion.

Cross-session edges (point payload, M = 128, contrast >= 3, agreement >= 4) alone vs cross-session + within-session edges, same solver (drift field, GNC-TLS, field prior), same
sigmas, then the ground-height vertical correction with the edges kept by the audit.  Reported per session (reference only): ATE 3D / horizontal / vertical after the horizontal
fusion and after the vertical correction; and the quality of the within-session edges against the reference (median error, share above 20 m).

usage: PYTHONPATH=. python experiments/phase6/intra_fuse_eval.py --repo . --payload <dir> --pts <ptsets> --cache <w7cache>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.riemannian_admm import Edge
from core.consensus.vertical import fuse_vertical, ground_height

HERE = Path(__file__).resolve().parent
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
    ap.add_argument("--M", type=int, default=128)
    a = ap.parse_args()
    repo = a.repo.resolve()
    ref_T = ae.m.make_ref_transform(ae.m.cpe.pae.tcd.inv._livox_extrinsic(repo))

    def cons_fn(A, B):
        z = np.load(a.payload / f"constraints_points_{a.M}_{A}__{B}.npz")
        ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
        return [(int(q), int(k), zz, float(s)) for q, k, zz, s, o in zip(z["q"], z["k"], z["z"], z["s"], ok) if o]

    S, P, odo, cross = ae.build(repo, "az30_rio_win150c100_ctrS", a.cache, (1.39, 0.91, 1.39, 0.91), (0.141, 0.578), cons_fn=cons_fn)
    intra, errs = [], []
    for i, n in enumerate(ae.NAMES):
        z = np.load(a.payload / f"constraints_points_{a.M}_{n}__{n}.npz")
        ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
        for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok]):
            intra.append(Edge(i, int(k), i, int(q), zz, *INTER))
            g = ref_T(S[n]["ref_xy"][q], S[n]["ref_yaw"][q], S[n]["ref_xy"][k], S[n]["ref_yaw"][k])
            errs.append(float(np.linalg.norm(zz[:2] - g[:2])))
        print(f"{n}: within-session closures accepted {int(ok.sum())}, index gap median {int(np.median(np.abs(z['q'][ok] - z['k'][ok]))) if ok.any() else 0}")
    e = np.array(errs)
    print(f"within-session edges vs reference: n {len(e)}, median error {np.median(e):.2f} m, share > 20 m {np.mean(e > 20):.3f}")
    Pz = [dict(np.load(a.pts / f"pts_ntu_{n}_oculii.npz")) for n in ae.NAMES]
    H = [ground_height(p["pts"], p["cnt"], p["R"], p["p"]) for p in Pz]
    print("ATE 3D / horizontal / vertical (m): after horizontal fusion -> after vertical correction")
    for label, edges in (("cross-session edges only", cross), ("cross-session + within-session closures", cross + intra)):
        F, keep = optimise_fields(P, odo, edges, 50, return_weights=True)
        C = fuse_vertical([len(p) for p in P], H, [(x.pa, x.ia, x.pb, x.ib) for x, k in zip(edges, keep) if k], spacing=50)
        print(f"{label}: {len(edges)} edges, {int(keep.sum())} kept")
        for i, n in enumerate(ae.NAMES):
            f, b = ve.comps(S[n], F[i]), ve.comps(S[n], F[i], C[i])
            print(f"   {n}: {f[0]:.1f}/{f[1]:.1f}/{f[2]:.1f}  ->  {b[0]:.1f}/{b[1]:.1f}/{b[2]:.1f}")


if __name__ == "__main__":
    main()
