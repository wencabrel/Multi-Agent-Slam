"""Phase 6: the multi-session UNION map against a union LiDAR reference on SNAIL (second dataset; same protocol as map_union_eval.py, horizontal xy).

The SNAIL sessions share the UTM frame, so no frame fitting is needed.  Reference = the union of the Hesai XT32 maps (snail_lidar_extract.py) placed with the reference trajectory
(utm50r_T_xt32), voxel 0.5 m, xy.  Radar maps (static points, every STEP-th frame, 150 points): ORACLE (reference radar poses), SINGLE (each session, odometry poses, own rigid
alignment), NAIVE UNION (consensus rigid placement, one rigid alignment), FUSED UNION (drift-field fusion, one rigid alignment).  F-score at tau = 1 / 2 m, precision on radar voxels,
recall on the reference voxels within COVER_M of the oracle union map.

usage: PYTHONPATH=. python experiments/phase6/snail_map_union_eval.py --repo . --data <snail dir> --constraints <dir> --lidar <snail_lidar dir> [--intra]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from core.consensus.central_field import optimise_fields
from core.consensus.placement import place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import compose, inverse, relative

HERE = Path(__file__).resolve().parent


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


mu = _load(HERE / "map_union_eval.py", "map_union_eval")
se = _load(HERE / "snail_eval.py", "snail_eval")
mo = _load(HERE.parent / "prototypes/p5_snail/make_odom_cache.py", "make_odom_cache")
ae = _load(HERE / "admm_eval.py", "admm_eval")
STEP, PER_FRAME = 3, 150
ROLE = {"R": "20240113/data2", "S": "20240113/data3", "D": "20231201/data2"}


def reference(repo, role):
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
    return tr, st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--constraints", type=Path, required=True)
    ap.add_argument("--lidar", type=Path, required=True)
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--intra", action="store_true")
    a = ap.parse_args()
    repo = a.repo.resolve()
    te = ae.m.te
    names = se.NAMES
    SS = {n: se.load(a.data, n) for n in names}
    # ---- poses: cross-session (+ within-session) edges, placement, fusion
    inter = []
    for ia, A in enumerate(names):
        for ib, B in enumerate(names):
            if A == B and not a.intra:
                continue
            z = np.load(a.constraints / f"constraints_{a.M}_{A}__{B}.npz")
            ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
            inter += [(ib, int(k), ia, int(q), zz) for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok])]
    P0 = [SS[n]["pose"].copy() for n in names]
    odo = [[(k, k + 1, relative(SS[n]["pose"][k], SS[n]["pose"][k + 1]), *se.ODO_SIG) for k in range(len(SS[n]["pose"]) - 1)] for n in names]
    Pb = place_sessions(P0, inter)
    Pf = optimise_fields(Pb, odo, [Edge(e[0], e[1], e[2], e[3], e[4], *se.INTER_SIG) for e in inter], 50)
    # ---- reference map (UTM minus an origin), oracle radar maps, reference radar positions
    origin = None
    ref_all, oracle, GT_rad, data = [], {}, {}, {}
    for i, n in enumerate(names):
        tr, st = reference(repo, n)
        L = np.load(a.lidar / f"lidar_{n}.npz")
        Tg = te.interp_gt(tr.t, tr.xyz, tr.quat_xyzw, L["t"])
        okL = np.isfinite(Tg).all((1, 2))
        w = np.einsum("nij,nj->ni", Tg[L["scan"]][:, :3, :3], L["pts"]) + Tg[L["scan"]][:, :3, 3]
        w = w[okL[L["scan"]]][:, :2]
        if origin is None:
            origin = w.mean(0)
        ref_all.append(mu.vox(w - origin))
        z = np.load(repo / f"outputs/p5_snail/cache/snail_{n}_oculii_ro.npz", allow_pickle=True)
        pts, off, R, p, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
        fr = np.arange(0, len(R), STEP)
        valid, Rg, pg, _ = st.at(t[fr])
        fr, Rg, pg = fr[valid], Rg[valid], pg[valid]
        rng = np.random.default_rng(0)
        pl = []
        for f in fr:
            Q = pts[off[f] : off[f + 1], :3]
            Q = Q[np.abs(Q[:, 2]) <= 4.0]
            pl.append(Q[rng.choice(len(Q), min(PER_FRAME, len(Q)), replace=False)] if len(Q) else np.zeros((0, 3)))
        oracle[n] = np.concatenate([(q @ Rg[k].T + pg[k])[:, :2] for k, q in enumerate(pl)]) - origin
        v2, Rk, pk, _ = st.at(SS[n]["t"])
        GT_rad[n] = np.where(np.isfinite(pk[:, :2]), pk[:, :2], np.nan) - origin
        data[n] = (fr, pl, R, p, t, v2 & np.isfinite(pk).all(1))
    ref = mu.vox(np.concatenate(ref_all))
    oracle_u = mu.vox(np.concatenate([oracle[n] for n in names]))
    cover = cKDTree(oracle_u).query_ball_point(ref, mu.COVER_M, return_length=True) > 0
    refc = ref[cover]
    print(json.dumps({"union_reference_voxels": int(len(ref)), "in_radar_area": int(cover.sum())}), flush=True)

    def place_points(n, Pk):
        fr, pl, R, p, t, _ = data[n]
        G = np.array([compose(Pk[k], inverse(SS[n]["pose"][k])) for k in range(len(Pk))])
        G[:, 2] = np.unwrap(G[:, 2])
        Gi = np.stack([np.interp(t[fr], SS[n]["t"], G[:, c]) for c in range(3)], 1)
        out = []
        for q, gi, f in zip(pl, Gi, fr):
            w = (q @ R[f].T + p[f])[:, :2]
            c, s = np.cos(gi[2]), np.sin(gi[2])
            out.append(np.stack([c * w[:, 0] - s * w[:, 1] + gi[0], s * w[:, 0] + c * w[:, 1] + gi[1]], 1))
        return np.concatenate(out)

    results = {"oracle_union": mu.score(oracle_u, ref, refc)}
    singles = {}
    for i, n in enumerate(names):
        ok = data[n][5]
        Rs, ts = mu.rigid2(SS[n]["pose"][ok][:, :2], GT_rad[n][ok])
        singles[n] = mu.score(place_points(n, SS[n]["pose"]) @ Rs.T + ts, ref, refc)
    results["single_sessions"] = singles
    for label, poses in (("naive_union_rigid_placement", Pb), ("fused_union", Pf)):
        M = np.concatenate([place_points(n, poses[i]) for i, n in enumerate(names)])
        est = np.concatenate([poses[i][data[n][5]][:, :2] for i, n in enumerate(names)])
        gt = np.concatenate([GT_rad[n][data[n][5]] for n in names])
        Ru, tu = mu.rigid2(est, gt)
        results[label] = mu.score(M @ Ru.T + tu, ref, refc)
    print(json.dumps(results), flush=True)
    for tau in ("tau1", "tau2"):
        b = max(r[tau]["F"] for r in singles.values())
        print(f"{tau}: best single {b:.3f} | naive union {results['naive_union_rigid_placement'][tau]['F']:.3f} | fused union {results['fused_union'][tau]['F']:.3f} | oracle union "
              f"{results['oracle_union'][tau]['F']:.3f} | fused / best single = {results['fused_union'][tau]['F'] / b:.2f}x")


if __name__ == "__main__":
    main()
