"""Phase 6: vertical drift and the ground-height correction on SNAIL (second dataset; the correction was developed on NTU).

Rebuilds the SNAIL fusion of snail_eval.py (constraints files, contrast >= C), applies core.consensus.vertical (variance components estimated from the data, no
reference), and scores horizontal / vertical / 3-D ATE per session against the 3-D reference positions of the full reference trajectories (rigid 3-D alignment):
odometry, horizontal fusion only, horizontal + vertical fusion.

usage: PYTHONPATH=. python experiments/phase6/snail_vertical_eval.py --repo . --data <snail dir> --out <constraints dir> --M 128 --contrast 3
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml

from core.consensus.central_field import optimise_fields
from core.consensus.placement import place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import relative
from core.consensus.vertical import fuse_vertical, ground_height

HERE = Path(__file__).resolve().parent


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


se = _load(HERE / "snail_eval.py", "snail_eval")
mo = _load(HERE.parent / "prototypes/p5_snail/make_odom_cache.py", "make_odom_cache")


def ref_positions(repo, role, t):
    """3-D reference positions of the radar at times t (the SNAIL full trajectory through the sensor extrinsics), valid mask."""
    sys.path.insert(0, str(repo))
    from core.pipeline.datasets.reference import read_snail_full_traj

    cfg = yaml.safe_load((repo / "experiments/configs/p5_snail.yaml").read_text())
    ext = yaml.safe_load((repo / cfg["extrinsics_config"]).read_text())
    at = mo._load(repo / "scripts/aspect_dependence_test.py", "aspect_dependence_test")
    sc = ext["sensors"]["oculii"]
    tr = read_snail_full_traj(repo / cfg["data_root"] / "full_trajs" / cfg["sessions"][role] / "utm50r_T_xt32.txt")
    bR_xt = np.array(ext["body_R_xt32"], float)
    bR_x36 = bR_xt @ np.array(ext["x36d_R_xt32"], float).T
    st = at.SensorTrajectory(tr.t, tr.xyz, tr.quat_xyzw, np.zeros(3), bR_xt, bR_x36 @ np.array(sc["x36d_R_sensor"]["default"], float), sc["body_p_sensor"], 0.5)
    valid, _R, p, _v = st.at(t)
    return valid, p


def umeyama3(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - ms).T @ (dst - md))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, md - R @ ms


def comps(est, ref, ok):
    R, t = umeyama3(est[ok], ref[ok])
    d = (est @ R.T + t - ref)[ok]
    return float(np.sqrt((d**2).sum(1).mean())), float(np.sqrt((d[:, :2] ** 2).sum(1).mean())), float(np.sqrt((d[:, 2] ** 2).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--contrast", type=float, default=3.0)
    ap.add_argument("--intra", action="store_true", help="include the within-session closures")
    a = ap.parse_args()
    repo = a.repo.resolve()
    names = se.NAMES
    S = {n: se.load(a.data, n) for n in names}
    inter = []
    for ia, A in enumerate(names):
        for ib, B in enumerate(names):
            if A == B and not a.intra:
                continue
            z = np.load(a.out / f"constraints_{a.M}_{A}__{B}.npz")
            ok = (z["contrast"] >= a.contrast) & (z["agree"] >= 4)
            inter += [(ib, int(k), ia, int(q), zz) for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok])]
    P = [S[n]["pose"].copy() for n in names]
    odo = [[(k, k + 1, relative(S[n]["pose"][k], S[n]["pose"][k + 1]), *se.ODO_SIG) for k in range(len(S[n]["pose"]) - 1)] for n in names]
    P0 = place_sessions(P, inter)
    E = [Edge(e[0], e[1], e[2], e[3], e[4], *se.INTER_SIG) for e in inter]
    F, keep = optimise_fields(P0, odo, E, 50, return_weights=True)
    H = []
    for n in names:
        Pz = np.load(a.data / f"snail_{n}.npz")
        H.append(ground_height(Pz["pts"], Pz["cnt"], Pz["R"], Pz["p"]))
    edges = [(e.pa, e.ia, e.pb, e.ib) for e, k in zip(E, keep) if k]
    C, info = fuse_vertical([len(p) for p in P0], H, edges, spacing=50, return_info=True)
    print(f"edges {len(E)}, kept by the audit {int(keep.sum())}; estimated vertical sigma per session (m/keyframe) {info['sigma_drift_per_keyframe_m']}, edge {info['sigma_edge_m']} m")
    print("ATE 3D / horizontal / vertical (m): odometry -> horizontal fusion -> horizontal + vertical fusion")
    for i, n in enumerate(names):
        valid, ref = ref_positions(repo, n, S[n]["t"])
        ok = valid & np.isfinite(ref).all(1)
        odo3 = S[n]["p"].copy()
        hor = np.c_[F[i][:, :2], S[n]["p"][:, 2]]
        both = np.c_[F[i][:, :2], S[n]["p"][:, 2] + C[i]]
        r = [comps(x, ref, ok) for x in (odo3, hor, both)]
        print(f"  {n}: " + "  ->  ".join(f"{x[0]:.1f}/{x[1]:.1f}/{x[2]:.1f}" for x in r))


if __name__ == "__main__":
    main()
