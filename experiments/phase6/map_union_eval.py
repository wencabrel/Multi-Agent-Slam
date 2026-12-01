"""Phase 6: the multi-session UNION map against a union LiDAR reference (guideline: fused F-score >= 30% above the best single-session map).  Horizontal (xy) maps.

Common frame: each session's reference frame (gt_odom) is mapped into the shared ENU-like frame of the keyframe references by a 2-D rigid transform fitted on its keyframes
(residual reported).  Reference = the union of the three sessions' Livox maps (voxel 0.5 m, projected to xy).  Radar maps (static points, every 3rd frame, 150 points):
  ORACLE      reference poses composed with the radar->Livox extrinsic (the ceiling),
  SINGLE      each session alone, odometry poses, aligned to the reference radar positions by its own rigid transform (generous: the reference is used per session),
  NAIVE UNION the three sessions placed by the consensus rigid placement (no drift correction), ONE rigid alignment of the union to the reference,
  FUSED UNION the sessions placed by the drift-field fusion (cross-session + within-session edges), ONE rigid alignment of the union.
F-score at tau = 1 / 2 m: precision on radar voxels, recall on the reference voxels within COVER_M of the oracle union map; also against the single-session maps.

usage: PYTHONPATH=. python experiments/phase6/map_union_eval.py --repo . --payload <dir> --cache <w7cache> --lidar <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from core.consensus.central_field import optimise_fields
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import compose, inverse

HERE = Path(__file__).resolve().parent
STEP, PER_FRAME, VOXEL, COVER_M = 3, 150, 0.5, 12.0
INTER = (1.39, np.radians(0.91))


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def vox(P, v=VOXEL):
    _, i = np.unique(np.floor(P / v).astype(np.int64), axis=0, return_index=True)
    return P[i]


def rigid2(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - ms).T @ (dst - md))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, md - R @ ms


def score(M, ref, cover_ref):
    Mv = vox(M)
    d_pr, _ = cKDTree(ref).query(Mv)
    d_rc, _ = cKDTree(Mv).query(cover_ref)
    row = {"voxels": int(len(Mv)), "median_accuracy_m": round(float(np.median(d_pr)), 2)}
    for tau in (1.0, 2.0):
        p, r = float((d_pr < tau).mean()), float((d_rc < tau).mean())
        row[f"tau{tau:g}"] = {"precision": round(p, 3), "recall": round(r, 3), "F": round(2 * p * r / max(p + r, 1e-9), 3)}
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--payload", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--lidar", type=Path, required=True)
    ap.add_argument("--M", type=int, default=128)
    a = ap.parse_args()
    repo = a.repo.resolve()
    ae = _load(HERE / "admm_eval.py", "admm_eval")
    te = ae.m.te
    E = ae.m.cpe.pae.tcd.inv._livox_extrinsic(repo)
    Et = E[:2, 3]
    psiE = float(np.arctan2(E[1, 0], E[0, 0]))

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
    Pf = optimise_fields(P, odo, cross + intra, 50)
    names = ae.NAMES
    R2 = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    # ---- per session: GT frame -> shared frame, reference LiDAR, radar frames
    ref_all, pf, GT_rad, data = [], {}, {}, {}
    for i, n in enumerate(names):
        Sn = S[n]
        g = ae.m.rfe.read_gt_odom(repo / f"data/ntu4dradlm/{n}/gt_odom.txt")
        Tk = te.interp_gt(g.t, g.xyz, g.quat_xyzw, Sn["t"])
        ok = np.isfinite(Tk).all((1, 2))
        Rg, tg = rigid2(Tk[ok][:, :2, 3], Sn["ref_xy"][ok])                      # gt frame -> shared frame (xy)
        res = np.linalg.norm(Tk[ok][:, :2, 3] @ Rg.T + tg - Sn["ref_xy"][ok], axis=1)
        print(f"{n}: gt-frame -> shared frame, residual RMS {np.sqrt(np.mean(res**2)):.2f} m", flush=True)
        L = np.load(a.lidar / f"lidar_{n}.npz")
        Tg = te.interp_gt(g.t, g.xyz, g.quat_xyzw, L["t"])
        okL = np.isfinite(Tg).all((1, 2))
        w = np.einsum("nij,nj->ni", Tg[L["scan"]][:, :3, :3], L["pts"]) + Tg[L["scan"]][:, :3, 3]
        ref_all.append(vox(w[okL[L["scan"]]][:, :2] @ Rg.T + tg))
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{n}_oculii_ro.npz")
        pts, off, R, p, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
        fr = np.arange(0, len(R), STEP)
        Tgf = te.interp_gt(g.t, g.xyz, g.quat_xyzw, t[fr])
        okf = np.isfinite(Tgf).all((1, 2))
        fr, Tgf = fr[okf], Tgf[okf]
        rng = np.random.default_rng(0)
        pl = []
        for f in fr:
            Q = pts[off[f] : off[f + 1], :3]
            Q = Q[np.abs(Q[:, 2]) <= 4.0]
            pl.append(Q[rng.choice(len(Q), min(PER_FRAME, len(Q)), replace=False)] if len(Q) else np.zeros((0, 3)))
        Tr = Tgf @ E
        pf[n] = np.concatenate([(q @ Tr[k, :3, :3].T + Tr[k, :3, 3])[:, :2] for k, q in enumerate(pl)]) @ Rg.T + tg     # oracle radar map in the shared frame
        # reference radar positions of the keyframes in the shared frame
        Tkr = (Tk @ E)[:, :2, 3] @ Rg.T + tg                                   # radar positions from the SAME reference trajectory (gt_odom) the LiDAR map is built from
        GT_rad[n] = np.where(np.isfinite(Tkr), Tkr, Sn["ref_xy"])
        data[n] = (fr, pl, R, p, t)
    ref = vox(np.concatenate(ref_all))
    oracle_u = vox(np.concatenate([pf[n] for n in names]))
    cover = cKDTree(oracle_u).query_ball_point(ref, COVER_M, return_length=True) > 0
    refc = ref[cover]
    print(json.dumps({"union_reference_voxels": int(len(ref)), "in_radar_area": int(cover.sum())}), flush=True)

    def place_points(n, Pk):
        """session n's points in the frame of the keyframe poses Pk (odometry frame world points, then the interpolated SE(2) correction G_k = Pk o P0_k^-1), xy."""
        fr, pl, R, p, t = data[n]
        G = np.array([compose(Pk[k], inverse(S[n]["pose"][k])) for k in range(len(Pk))])
        G[:, 2] = np.unwrap(G[:, 2])
        Gi = np.stack([np.interp(t[fr], S[n]["t"], G[:, c]) for c in range(3)], 1)
        out = []
        for q, gi, f in zip(pl, Gi, fr):
            w = (q @ R[f].T + p[f])[:, :2]
            c, s = np.cos(gi[2]), np.sin(gi[2])
            out.append(np.stack([c * w[:, 0] - s * w[:, 1] + gi[0], s * w[:, 0] + c * w[:, 1] + gi[1]], 1))
        return np.concatenate(out)

    results = {"oracle_union": score(oracle_u, ref, refc)}
    singles = {}
    for i, n in enumerate(names):                                           # each session alone, own rigid alignment to the reference
        M = place_points(n, S[n]["pose"])
        Rs, ts = rigid2(S[n]["pose"][:, :2], GT_rad[n])
        singles[n] = score(M @ Rs.T + ts, ref, refc)
    results["single_sessions"] = singles
    for label, poses in (("naive_union_rigid_placement", P), ("fused_union", Pf)):
        M = np.concatenate([place_points(n, poses[i]) for i, n in enumerate(names)])
        kf_est = np.concatenate([poses[i][:, :2] for i in range(len(names))])
        kf_ref = np.concatenate([GT_rad[n] for n in names])
        Ru, tu = rigid2(kf_est, kf_ref)
        results[label] = score(M @ Ru.T + tu, ref, refc)
    print(json.dumps(results), flush=True)
    best = max(singles.values(), key=lambda r: r["tau2"]["F"])
    for tau in ("tau1", "tau2"):
        b = max(r[tau]["F"] for r in singles.values())
        print(f"{tau}: best single-session F {b:.3f} | naive union {results['naive_union_rigid_placement'][tau]['F']:.3f} | fused union {results['fused_union'][tau]['F']:.3f} "
              f"| oracle union {results['oracle_union'][tau]['F']:.3f} | fused / best single = {results['fused_union'][tau]['F'] / b:.2f}x")


if __name__ == "__main__":
    main()
