"""Design: docs/design/map_optimizer.md

Render-time pose alignment of a target view against a source photograph with known depth (own algorithm, no learning).

The cross-session poses of Phase 6 are off by ~1.5 m / 4.5 deg after registration from the radar; the renderer needs ~0.15 m / 0.3 deg.  The source photograph, with the depth triangulated from its own
session (flow_depth.reference_depth), is a local 3-D map in the SOURCE session's frame.  SIFT features of the source that have a valid depth become 3-D points; their matches in the target photograph give
a PnP problem (RANSAC + Levenberg-Marquardt refinement) started from the registered pose.  The result is the target camera pose in the source session's frame.
"""

from __future__ import annotations

import cv2
import numpy as np

_STATE = {"sift": None, "bfm": None}


def _feats(img_bgr, mask_uint8):
    if _STATE["sift"] is None:
        _STATE["sift"] = cv2.SIFT_create(6000)
        _STATE["bfm"] = cv2.BFMatcher(cv2.NORM_L2)
    return _STATE["sift"].detectAndCompute(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), mask_uint8)


def align_pose(
    target_img,
    init_cam,
    src_img,
    src_cam,
    src_depth,
    src_valid,
    K,
    mask_uint8=None,
    far=190.0,
    reproj_px=2.0,
    min_inliers=25,
):
    """-> (world <- camera 4x4 of the target, inlier count) or (None, 0).  Cameras are OpenCV (x right, y down, z forward) world <- camera; src_depth is z in the source camera."""
    ks, ds = _feats(src_img, mask_uint8)
    kt, dt = _feats(target_img, mask_uint8)
    if ds is None or dt is None or len(ks) < 50 or len(kt) < 50:
        return None, 0
    mm = [m for m, n in _STATE["bfm"].knnMatch(ds, dt, k=2) if m.distance < 0.75 * n.distance]
    if len(mm) < min_inliers + 5:
        return None, 0
    ps = np.float64([ks[m.queryIdx].pt for m in mm])
    pt = np.float64([kt[m.trainIdx].pt for m in mm])
    H, W = src_depth.shape
    v, u = np.clip(ps[:, 1].astype(int), 0, H - 1), np.clip(ps[:, 0].astype(int), 0, W - 1)
    z = src_depth[v, u]
    ok = (z < far) & src_valid[v, u]
    if ok.sum() < min_inliers + 5:
        return None, 0
    rays = (
        np.stack(
            [
                (ps[ok, 0] - K[0, 2]) / K[0, 0],
                (ps[ok, 1] - K[1, 2]) / K[1, 1],
                np.ones(int(ok.sum())),
            ],
            1,
        )
        * z[ok, None]
    )
    Xw = rays @ src_cam[:3, :3].T + src_cam[:3, 3]
    w2c0 = np.linalg.inv(init_cam)
    rv0, _ = cv2.Rodrigues(w2c0[:3, :3])
    good, rv, tv, inl = cv2.solvePnPRansac(
        Xw,
        pt[ok],
        K,
        None,
        rv0,
        w2c0[:3, 3].copy(),
        useExtrinsicGuess=True,
        reprojectionError=reproj_px,
        iterationsCount=1000,
    )
    if not good or inl is None or len(inl) < min_inliers:
        return None, 0
    rv, tv = cv2.solvePnPRefineLM(Xw[inl[:, 0]], pt[ok][inl[:, 0]], K, None, rv, tv)
    R, _ = cv2.Rodrigues(rv)
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = tv.ravel()
    return np.linalg.inv(w2c), int(len(inl))


def refine_by_flow(
    render_bgr, target_bgr, depth, cam, K, valid=None, max_depth=60.0, n_pix=30000, seed=0
):
    """Direct refinement of a target pose from the residual motion between a rendering and the target photograph.

    PnP on SIFT matches is dominated by distant structure, which constrains translation weakly: measured (NTU loop2, 2026-12-03) the far field was registered to 1.1 px but the road in the foreground was still
    7 px off.  Here the dense flow (DIS) render -> photograph, together with the depth of the render (target camera frame), gives for each pixel the 3-D point X and where it should project; a robust 6-DoF
    least squares (soft-L1) finds the correction T (old camera frame -> new camera frame, X_new = R X + t) with pi(T X) = x + flow.  -> (new world <- camera 4x4, residual median px after, before) or (None, ..).
    """
    from scipy.optimize import least_squares

    from core.rendering.flow_depth import dense_flow

    def g(im):
        return cv2.cvtColor(
            (np.clip(im, 0, 1) * 255).astype(np.uint8) if im.dtype != np.uint8 else im,
            cv2.COLOR_BGR2GRAY,
        )

    fl = dense_flow(g(render_bgr), g(target_bgr))
    H, W = depth.shape
    vs, us = np.mgrid[0:H, 0:W]
    ok = (depth < max_depth) & (depth > 0.8)
    if valid is not None:
        ok &= valid
    ok &= render_bgr.reshape(H, W, -1).sum(2) > 0
    idx = np.flatnonzero(ok.ravel())
    if len(idx) < 500:
        return None, np.nan, np.nan
    idx = np.random.default_rng(seed).choice(idx, min(n_pix, len(idx)), replace=False)
    u, v, z = (
        us.ravel()[idx].astype(np.float64),
        vs.ravel()[idx].astype(np.float64),
        depth.ravel()[idx].astype(np.float64),
    )
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    tu, tv = u + fl.reshape(-1, 2)[idx, 0], v + fl.reshape(-1, 2)[idx, 1]

    def res(p):
        R = cv2.Rodrigues(p[:3])[0]
        Y = X @ R.T + p[3:]
        zz = np.maximum(Y[:, 2], 1e-3)
        return np.concatenate(
            [K[0, 0] * Y[:, 0] / zz + K[0, 2] - tu, K[1, 1] * Y[:, 1] / zz + K[1, 2] - tv]
        )

    r0 = np.median(np.abs(res(np.zeros(6))))
    sol = least_squares(res, np.zeros(6), loss="soft_l1", f_scale=1.5, max_nfev=60)
    r1 = np.median(np.abs(res(sol.x)))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(sol.x[:3])[0]
    T[:3, 3] = sol.x[3:]
    return cam @ np.linalg.inv(T), float(r1), float(r0)
