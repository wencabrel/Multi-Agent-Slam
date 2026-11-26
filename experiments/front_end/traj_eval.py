"""Trajectory evaluation for Phase 2 (GT used for scoring only).

Super4DR §V-B3: NTU4DRadLM is evaluated "with the same approach as 4DRadarSLAM [1]"; Table III gives
RPE in m and deg, which is NOT the rpg_trajectory_evaluation %, deg/m form of the NTU4DRadLM paper.
Protocol identified empirically (2026-11-26): scan-to-scan GICP (open3d, 0.5 m voxels) on NTU,
scored under 8 candidate protocols, against Table III's GICP rows:
  RPE over 100 radar frames, RMSE:  loop2 2.403 m / 2.849 deg (paper 2.448 / 2.517),
                                    loop3 3.206 m / 2.654 deg (paper 3.161 / 2.052),
                                    cp    0.434 m / 1.461 deg (paper 0.192 / 1.184);
  every other candidate (1 / 10 frames, 1 s, 1 / 10 / 100 m, rpg 10-50 %) is off by 2-30x.
  evo_rpe --delta 100 (frames) with evo's GT association is ~20-25 % higher (loop2 2.988 m).
Primary metrics (used for the Table III comparison):
  * rpe_m / rpe_deg: RMSE over ALL pairs (i, i+100 radar frames), GT interpolated at radar stamps,
    error of (T_gt_i^-1 T_gt_j)^-1 (T_est_i^-1 T_est_j): translation norm and rotation angle.
  * ate_m: RMSE of positions after rigid SE(3) Umeyama alignment (no scale).
Also reported: rpg-style RE (10-50 % of path; mean, m / deg) and KITTI t_rel / r_rel (100-800 m).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def interp_gt(t_gt, xyz, quat_xyzw, t_query):
    """GT poses [K, 4, 4] at t_query (linear position, slerp rotation); NaN outside the span."""
    ok = (t_query >= t_gt[0]) & (t_query <= t_gt[-1])
    T = np.full((len(t_query), 4, 4), np.nan)
    tq = t_query[ok]
    T[ok, :3, :3] = Slerp(t_gt, Rotation.from_quat(quat_xyzw))(tq).as_matrix()
    for k in range(3):
        T[ok, k, 3] = np.interp(tq, t_gt, xyz[:, k])
    T[ok, 3] = (0, 0, 0, 1)
    return T


def umeyama_se3(src, dst):
    """R, t minimising sum ||R src + t - dst||^2 (no scale)."""
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - md).T @ (src - ms))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    return R, md - R @ ms


def ate(T_est, T_gt):
    R, t = umeyama_se3(T_est[:, :3, 3], T_gt[:, :3, 3])
    e = T_est[:, :3, 3] @ R.T + t - T_gt[:, :3, 3]
    return float(np.sqrt((e * e).sum(1).mean())), (R, t)


def _rel(T, i, j):
    return np.linalg.inv(T[i]) @ T[j]


def _rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def relative_errors(T_est, T_gt, lengths):
    """-> {d: (trans errors [m], rot errors [deg])} over all start indices."""
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(T_gt[:, :3, 3], axis=0), axis=1))]
    out = {}
    for d in lengths:
        te, re = [], []
        js = np.searchsorted(path, path + d)
        for i, j in enumerate(js):
            if j >= len(path):
                break
            E = np.linalg.inv(_rel(T_gt, i, j)) @ _rel(T_est, i, j)
            te.append(np.linalg.norm(E[:3, 3]))
            re.append(_rot_deg(E[:3, :3]))
        out[d] = (np.array(te), np.array(re))
    return out, path[-1]


def rpe_frames(T_est, T_gt, delta: int = 100):
    """RMSE over all pairs (i, i + delta frames): (translation m, rotation deg)."""
    n = len(T_est)
    if n <= delta:
        return float("nan"), float("nan")
    i = np.arange(n - delta)
    Rg = np.linalg.inv(T_gt[i]) @ T_gt[i + delta]
    Re = np.linalg.inv(T_est[i]) @ T_est[i + delta]
    E = np.linalg.inv(Rg) @ Re
    tr = np.linalg.norm(E[:, :3, 3], axis=1)
    ro = np.degrees(np.arccos(np.clip((np.trace(E[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return float(np.sqrt((tr**2).mean())), float(np.sqrt((ro**2).mean()))


def evaluate(T_est, T_gt):
    """T_est, T_gt [K, 4, 4] at the same stamps (any frames; each trajectory relative to its own
    start). -> dict of metrics."""
    ok = np.isfinite(T_gt).all((1, 2)) & np.isfinite(T_est).all((1, 2))
    T_est, T_gt = T_est[ok], T_gt[ok]
    L = float(np.sum(np.linalg.norm(np.diff(T_gt[:, :3, 3], axis=0), axis=1)))
    rpg, _ = relative_errors(T_est, T_gt, [f * L for f in (0.1, 0.2, 0.3, 0.4, 0.5)])
    kitti, _ = relative_errors(T_est, T_gt, [d for d in range(100, 801, 100) if d < L])
    te = np.concatenate([v[0] for v in rpg.values()])
    re = np.concatenate([v[1] for v in rpg.values()])
    kt = [v[0].mean() / d * 100 for d, v in kitti.items() if len(v[0])]
    kr = [v[1].mean() / d * 100 for d, v in kitti.items() if len(v[1])]
    a, _ = ate(T_est, T_gt)
    f_t, f_r = rpe_frames(T_est, T_gt, 100)
    return dict(
        frames=int(ok.sum()), path_m=round(L, 1), ate_m=round(a, 3),
        rpe_m=round(f_t, 3), rpe_deg=round(f_r, 3),
        rpg_re_m=round(float(te.mean()), 3), rpg_re_deg=round(float(re.mean()), 3),
        kitti_t_pct=round(float(np.mean(kt)), 3) if kt else None,
        kitti_r_deg_per_100m=round(float(np.mean(kr)), 3) if kr else None,
    )  # fmt: skip


def integrate(T_rel):
    """Relative poses T_k (x_{k+1} = T_k x_k) [K-1, 4, 4] -> poses of frame k in frame 0 [K, 4, 4]."""
    W = [np.eye(4)]
    for T in T_rel:
        W.append(W[-1] @ np.linalg.inv(T))
    return np.stack(W)
