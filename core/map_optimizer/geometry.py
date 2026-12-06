"""Design: docs/design/map_optimizer.md

Phase 3 geometry for NTU4DRadLM cp: ground-truth poses, the sensor chain, pinhole cameras for the CUDA rasterizer, map metrics.

Frames: gt_odom.txt is the Livox frame (world <- livox).  calib_radar_to_livox gives livox <- radar; calib_radar_to_rgb gives cam <- radar (p_c = R p_r + T, OpenCV convention: x right, y down,
z forward).  world <- radar(t) = G(t) E;  world <- cam(t) = G(t) E inv(C), C the 4x4 of calib_radar_to_rgb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _se3(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _kv(path):
    return {
        ln.split(":")[0].strip(): np.array(ln.split(":", 1)[1].split(), float)
        for ln in Path(path).read_text().splitlines()
        if ":" in ln and not ln.startswith("#")
    }


class CpRig:
    """gt poses interpolated in time (SLERP + linear) and the radar / camera extrinsics."""

    def __init__(self, repo, traj="cp"):
        repo = Path(repo)
        d = np.loadtxt(repo / "data/ntu4dradlm" / traj / "gt_odom.txt")
        self.t_gt, self.p_gt, self.q_gt = d[:, 0], d[:, 1:4], d[:, 4:8]  # tx ty tz qx qy qz qw
        self.slerp = Slerp(self.t_gt, Rotation.from_quat(self.q_gt))
        cal = repo / "data/ntu4dradlm/calib"
        v = _kv(cal / "calib_radar_to_livox.txt")
        self.E = _se3(v["R"].reshape(3, 3), v["T"])  # livox <- radar
        v = _kv(cal / "calib_radar_to_rgb.txt")
        self.C = _se3(v["R"].reshape(3, 3), v["T"])  # cam <- radar
        c = _kv(cal / "calib_cam_rgb.txt")
        self.K, self.dist, self.size = (
            c["K_00"].reshape(3, 3),
            c["D_00"][:5],
            tuple(int(x) for x in c["S_00"]),
        )  # size (W, H)

    def G(self, t):
        """world <- livox at time t [4, 4] (None if t is outside the ground truth)."""
        if t < self.t_gt[0] or t > self.t_gt[-1]:
            return None
        return _se3(
            self.slerp([t]).as_matrix()[0],
            [np.interp(t, self.t_gt, self.p_gt[:, k]) for k in range(3)],
        )

    def world_radar(self, t):
        G = self.G(t)
        return None if G is None else G @ self.E

    def world_cam(self, t):
        G = self.G(t)
        return None if G is None else G @ self.E @ np.linalg.inv(self.C)


class EstimatedRig(CpRig):
    """The same rig with the Livox-frame pose G(t) replaced by an ESTIMATED radar trajectory (position linear, rotation slerp), so that every downstream step (radar map, ground completion, cameras) takes its
    poses from the odometry instead of the reference.  est_T: [K, 4, 4] world <- radar poses at est_t (already expressed in the world frame used for scoring, e.g. rigidly aligned to the reference).
    """

    def __init__(self, repo, est_t, est_T, traj="cp"):
        super().__init__(repo, traj)
        self._t = np.asarray(est_t, float)
        self._p = np.asarray(est_T)[:, :3, 3]
        self._slerp = Slerp(self._t, Rotation.from_matrix(np.asarray(est_T)[:, :3, :3]))
        self._Einv = np.linalg.inv(self.E)

    def G(self, t):
        if t < self._t[0] or t > self._t[-1]:
            return None
        Tr = _se3(
            self._slerp([t]).as_matrix()[0],
            [np.interp(t, self._t, self._p[:, k]) for k in range(3)],
        )
        return Tr @ self._Einv  # world_radar = G @ E


def undistort_maps(K, dist, size):
    import cv2

    return cv2.initUndistortRectifyMap(K, dist, None, K, size, cv2.CV_32FC1)


def rasterizer_matrices(world_cam: np.ndarray, K: np.ndarray, size, znear=0.1, zfar=200.0):
    """the 3DGS conventions: world_view = (cam <- world)^T (row-vector convention), full_proj = world_view @ proj^T-ish; returns (world_view, full_proj, camera_center, tanfovx, tanfovy)."""
    W, H = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    tanx, tany = W / (2 * fx), H / (2 * fy)
    w2c = np.linalg.inv(world_cam)
    P = np.zeros((4, 4))
    # clip.w = +z (OpenCV axes), pixel = ((ndc + 1) * S - 1) / 2 (the rasterizer's ndc2Pix, pixel centres at integers) => u = fx x/z + cx exactly with
    # P00 = 2 fx / W, P02 = (2 cx + 1) / W - 1 (and the same for y).  (The OpenGL form (r + l) / (r - l) has the opposite sign for w = +z: a 28 px error at cx = 333, found by a render test.)
    P[0, 0] = 2 * fx / W
    P[1, 1] = 2 * fy / H
    P[0, 2] = (2 * cx + 1) / W - 1
    P[1, 2] = (2 * cy + 1) / H - 1
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    wv = w2c.T
    full = wv @ P.T
    return wv, full, world_cam[:3, 3], tanx, tany


def fscore_cd_mhd(pred: np.ndarray, gt: np.ndarray, tau: float = 0.3):
    """pred, gt [N, 3]: precision / recall / F-score at tau (m), L1 Chamfer distance (mean of the two mean nearest-neighbour distances), modified Hausdorff (max of the two means)."""
    from scipy.spatial import cKDTree

    d_pg, _ = cKDTree(gt).query(pred)
    d_gp, _ = cKDTree(pred).query(gt)
    p, r = float((d_pg < tau).mean()), float((d_gp < tau).mean())
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {
        "precision": p,
        "recall": r,
        "fscore": f,
        "cd": float(0.5 * (d_pg.mean() + d_gp.mean())),
        "mhd": float(max(d_pg.mean(), d_gp.mean())),
    }
