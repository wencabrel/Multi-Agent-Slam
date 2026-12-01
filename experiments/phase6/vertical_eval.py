"""Phase 6: vertical (z) drift after the horizontal fusion, and a ground-height correction (reference only for scoring).

Splits the fused 3-D ATE of the NTU sessions into horizontal and vertical parts, then applies core.consensus.vertical (ground heights of matched keyframes) and reports
the vertical and 3-D ATE per session before / after, for a few variants (all edges or same-direction only, knot spacing 25 / 50 / 100).

usage: PYTHONPATH=. python experiments/phase6/vertical_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache> --pts <ptsets>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.vertical import fuse_vertical, ground_height

spec = importlib.util.spec_from_file_location("admm_eval", Path(__file__).resolve().parent / "admm_eval.py")
ae = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ae)
m = ae.m


def comps(Sn, xy_yaw, zc=None):
    n = len(xy_yaw)
    T = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        dth = xy_yaw[i, 2] - Sn["pose"][i, 2]
        c, s = np.cos(dth), np.sin(dth)
        T[i, :3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ Sn["R"][i]
        T[i, :3, 3] = [xy_yaw[i, 0], xy_yaw[i, 1], Sn["p"][i, 2] + (0 if zc is None else zc[i])]
    ok = np.isfinite(Sn["gt4"]).all((1, 2))
    R, t = m.te.umeyama_se3(T[ok][:, :3, 3], Sn["gt4"][ok][:, :3, 3])[:2]
    d = ((T[:, :3, 3] @ R.T + t) - Sn["gt4"][:, :3, 3])[ok]
    return float(np.sqrt((d**2).sum(1).mean())), float(np.sqrt((d[:, :2] ** 2).sum(1).mean())), float(np.sqrt((d[:, 2] ** 2).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pts", type=Path, required=True)
    a = ap.parse_args()
    S, P0, odo, inter = ae.build(a.repo.resolve(), a.variant, a.cache, (1.39, 0.91, 1.39, 0.91), (0.141, 0.578))
    F, keep = optimise_fields(P0, odo, inter, 50, return_weights=True)
    for i, n in enumerate(ae.NAMES):
        o, f = comps(S[n], S[n]["pose"]), comps(S[n], F[i])
        print(f"{n}: ATE 3D/horizontal/vertical odometry {o[0]:.1f}/{o[1]:.1f}/{o[2]:.1f}  fused {f[0]:.1f}/{f[1]:.1f}/{f[2]:.1f}")
    Pz = [dict(np.load(a.pts / f"pts_ntu_{n}_oculii.npz")) for n in ae.NAMES]
    H = [ground_height(p["pts"], p["cnt"], p["R"], p["p"]) for p in Pz]
    ed = [(e.pa, e.ia, e.pb, e.ib, abs(e.z[2]) < np.pi / 2) for e, k in zip(inter, keep) if k]
    print("ATE 3D / horizontal / vertical (m): odometry -> horizontal fusion -> + vertical fusion (variance components estimated from the data, no reference)")
    C, info = fuse_vertical([len(p) for p in P0], H, [e[:4] for e in ed], spacing=50, return_info=True)
    print(f"estimated vertical sigma per session (m/keyframe) {info['sigma_drift_per_keyframe_m']}, edge {info['sigma_edge_m']} m")
    for i, n in enumerate(ae.NAMES):
        o, f, b = comps(S[n], S[n]["pose"]), comps(S[n], F[i]), comps(S[n], F[i], C[i])
        print(f"  {n}: {o[0]:.1f}/{o[1]:.1f}/{o[2]:.1f}  ->  {f[0]:.1f}/{f[1]:.1f}/{f[2]:.1f}  ->  {b[0]:.1f}/{b[1]:.1f}/{b[2]:.1f}")
    print("variants (vertical ATE per session | 3-D ATE per session):")
    for name, sel, sp in (("all edges, spacing 25", lambda e: True, 25), ("all edges, spacing 100", lambda e: True, 100), ("same-direction edges only", lambda e: e[4], 50)):
        E = [e[:4] for e in ed if sel(e)]
        Cv = fuse_vertical([len(p) for p in P0], H, E, spacing=sp)
        r = [comps(S[n], F[i], Cv[i]) for i, n in enumerate(ae.NAMES)]
        print(f"  {name:30s} edges {len(E):3d} | {[round(x[2], 1) for x in r]} | {[round(x[0], 1) for x in r]}")


if __name__ == "__main__":
    main()
