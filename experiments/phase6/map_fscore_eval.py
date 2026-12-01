"""Phase 6: map accuracy against an independent LiDAR reference map: F-score / accuracy of the radar map with the odometry poses vs the fused poses (reference only for scoring).

Reference map: Livox scans (lidar_extract.py) placed with the reference trajectory (gt_odom, the Livox frame), voxel-downsampled.  Radar map: the static radar points of every
STEP-th frame (PER_FRAME points, |z_sensor| <= 4 m) placed with (a) ORACLE = the reference poses composed with the radar->Livox extrinsic (what perfect poses give), (b) ODOMETRY = the
radar-inertial odometry, (c) FUSED = the three-session drift-field fusion (horizontal) + the ground-height vertical correction, interpolated to the frames by time.  (b) and (c) are each
rigidly aligned to the reference radar positions (3-D Umeyama over the keyframes) before the map is compared, as in a trajectory evaluation.
Metrics at tau = 1 and 2 m (voxel 0.5 m): precision = share of radar-map voxels within tau of the reference, recall = share of the reference voxels that lie within COVER_M of the ORACLE
radar map (the area the radar can see) and within tau of the radar map, F-score, and the median distance radar -> reference.

usage: PYTHONPATH=. python experiments/phase6/map_fscore_eval.py --repo . --cache <w7cache> --pts <ptsets> --lidar <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from core.consensus.central_field import optimise_fields
from core.consensus.trajectory_pgo import compose, inverse
from core.consensus.vertical import fuse_vertical, ground_height

HERE = Path(__file__).resolve().parent
STEP, PER_FRAME, VOXEL, COVER_M = 3, 150, 0.5, 12.0


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def voxel(P, v=VOXEL):
    k = np.floor(P / v).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return P[i]


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - ms).T @ (dst - md))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, md - R @ ms


def interp_series(t_frames, t_kf, X):
    return np.stack([np.interp(t_frames, t_kf, X[:, c]) for c in range(X.shape[1])], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--pts", type=Path, required=True)
    ap.add_argument("--lidar", type=Path, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    ae = _load(HERE / "admm_eval.py", "admm_eval")
    m, te = ae.m, ae.m.te
    S, P, odo, inter = ae.build(repo, "az30_rio_win150c100_ctrS", a.cache, (1.39, 0.91, 1.39, 0.91), (0.141, 0.578))
    F, keep = optimise_fields(P, odo, inter, 50, return_weights=True)
    Pz = [dict(np.load(a.pts / f"pts_ntu_{n}_oculii.npz")) for n in ae.NAMES]
    H = [ground_height(p["pts"], p["cnt"], p["R"], p["p"]) for p in Pz]
    Cz = fuse_vertical([len(p) for p in P], H, [(e.pa, e.ia, e.pb, e.ib) for e, k in zip(inter, keep) if k], spacing=50)
    E = ae.m.cpe.pae.tcd.inv._livox_extrinsic(repo)                       # radar -> Livox
    out = {}
    for i, n in enumerate(ae.NAMES):
        Sn = S[n]
        g = ae.m.rfe.read_gt_odom(repo / f"data/ntu4dradlm/{n}/gt_odom.txt")
        L = np.load(a.lidar / f"lidar_{n}.npz")
        Tg = te.interp_gt(g.t, g.xyz, g.quat_xyzw, L["t"])
        okL = np.isfinite(Tg).all((1, 2))
        ref = np.einsum("nij,nj->ni", Tg[L["scan"]][:, :3, :3], L["pts"]) + Tg[L["scan"]][:, :3, 3]
        ref = voxel(ref[okL[L["scan"]]])
        # radar frames
        z = np.load(repo / f"outputs/p5_snail/cache/ntu_{n}_oculii_ro.npz")
        pts, off, R, p, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
        fr = np.arange(0, len(R), STEP)
        Tgf = te.interp_gt(g.t, g.xyz, g.quat_xyzw, t[fr])
        okf = np.isfinite(Tgf).all((1, 2))
        fr, Tgf = fr[okf], Tgf[okf]
        rng = np.random.default_rng(0)
        pf = []
        for f in fr:
            Q = pts[off[f] : off[f + 1], :3]
            Q = Q[np.abs(Q[:, 2]) <= 4.0]
            pf.append(Q[rng.choice(len(Q), min(PER_FRAME, len(Q)), replace=False)] if len(Q) else np.zeros((0, 3)))
        # (a) oracle: GT radar pose = T_gt_livox @ E
        Tr = Tgf @ E
        oracle = np.concatenate([q @ Tr[k, :3, :3].T + Tr[k, :3, 3] for k, q in enumerate(pf)])
        # (b)/(c) own-frame world points, then the corrections
        w0 = [q @ R[f].T + p[f] for q, f in zip(pf, fr)]
        kfpos = lambda poses, cz: np.c_[poses[:, 0], poses[:, 1], Sn["p"][:, 2] + cz]
        Gx = lambda Pk: np.array([compose(Pk[k], inverse(Sn["pose"][k])) for k in range(len(Pk))])
        def place(Pk, cz):
            G = Gx(Pk)
            G[:, 2] = np.unwrap(G[:, 2])
            Gi, Czi = interp_series(t[fr], Sn["t"], G), np.interp(t[fr], Sn["t"], cz)
            out_pts = []
            for q, gi, c in zip(w0, Gi, Czi):
                cc, ss = np.cos(gi[2]), np.sin(gi[2])
                out_pts.append(np.stack([cc * q[:, 0] - ss * q[:, 1] + gi[0], ss * q[:, 0] + cc * q[:, 1] + gi[1], q[:, 2] + c], 1))
            # alignment to the reference radar positions (keyframes)
            kf_est = kfpos(Pk, cz)
            Tk = te.interp_gt(g.t, g.xyz, g.quat_xyzw, Sn["t"])
            okk = np.isfinite(Tk).all((1, 2))
            Tkr = Tk @ E
            Ra, ta = umeyama(kf_est[okk], Tkr[okk][:, :3, 3])
            return np.concatenate(out_pts) @ Ra.T + ta
        mp = {"oracle": oracle, "odometry": place(Sn["pose"], np.zeros(len(Sn["pose"]))), "fused": place(F[i], Cz[i])}
        tref = cKDTree(ref)
        cover = cKDTree(voxel(oracle)).query_ball_point(ref, COVER_M, return_length=True) > 0     # reference voxels inside the radar-visible area
        refc = ref[cover]
        res = {}
        for name, M in mp.items():
            Mv = voxel(M)
            d_pr, _ = tref.query(Mv)
            d_rc, _ = cKDTree(Mv).query(refc)
            row = {"radar_voxels": int(len(Mv)), "median_accuracy_m": round(float(np.median(d_pr)), 2)}
            for tau in (1.0, 2.0):
                P_, R_ = float((d_pr < tau).mean()), float((d_rc < tau).mean())
                row[f"tau{tau:g}"] = {"precision": round(P_, 3), "recall": round(R_, 3), "F": round(2 * P_ * R_ / max(P_ + R_, 1e-9), 3)}
            res[name] = row
        out[n] = {"reference_voxels": int(len(ref)), "reference_voxels_in_radar_area": int(cover.sum()), **res}
        print(json.dumps({n: out[n]}), flush=True)


if __name__ == "__main__":
    main()
