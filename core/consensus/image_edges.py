"""Design: docs/design/map_optimizer.md

Cross-session rotation edges from images (own algorithm).

Measured defect (NTU, 2026-12-03): the Phase 6 fused poses have a cross-session rotation residual of about 4-5 deg (loop1 <-> loop2 median 4.79 deg, loop2 <-> loop3 3.36 deg).  The radar inter-session
edges constrain translation well but rotation poorly, because the rotation signal in a radar point cloud is weaker than in an image.  The same measurement from images, through the essential matrix
with the known intrinsics, is accurate to about 0.3 deg per pair.

Each cross-session image pair contributes ONE inter-session edge: the relative rotation measured from the essential matrix becomes the yaw (SE(2) rotation) component, the translation is left free (large
sigma), the rotation is tight (small sigma).  Edges go into the existing `optimise_fields` solver alongside the radar edges, with the same GNC-TLS outlier rejection.
"""

from __future__ import annotations

import numpy as np

from core.consensus.riemannian_admm import Edge

_STATE = {"sift": None, "bfm": None}


def _features(img_bgr, mask_uint8):
    import cv2

    if _STATE["sift"] is None:
        _STATE["sift"] = cv2.SIFT_create(6000)
        _STATE["bfm"] = cv2.BFMatcher(cv2.NORM_L2)
    return _STATE["sift"].detectAndCompute(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), mask_uint8)


def _match_lowe(da, db, ratio=0.75):
    mm = _STATE["bfm"].knnMatch(da, db, k=2)
    return [m for m, n in mm if m.distance < ratio * n.distance]


def essential_rotation(img_a, img_b, K, mask_uint8, min_inliers: int = 40):
    """-> (yaw rad, inliers) or (None, 0).  The rotation that takes a 3-D point expressed in camera a's frame to camera b's frame; its yaw component is the SE(2) rotation around z."""
    import cv2

    ka, da = _features(img_a, mask_uint8)
    kb, db = _features(img_b, mask_uint8)
    if da is None or db is None or len(ka) < 50 or len(kb) < 50:
        return None, 0
    mm = _match_lowe(da, db)
    if len(mm) < 40:
        return None, 0
    pa = np.float32([ka[m.queryIdx].pt for m in mm])
    pb = np.float32([kb[m.trainIdx].pt for m in mm])
    E, inl = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3) or inl is None or int(inl.sum()) < min_inliers:
        return None, 0
    _, Ri, _, _ = cv2.recoverPose(E, pa, pb, K, mask=inl)
    yaw = float(np.arctan2(Ri[1, 0], Ri[0, 0]))
    return yaw, int(inl.sum())


def build_image_rotation_edges(
    sessions,
    S,
    F_images,
    cameras_per_session,
    image_frames,
    max_dist_m: float = 5.0,
    max_head_deg: float = 20.0,
    step: int = 8,
    st: float = 10.0,
    sr_deg: float = 0.3,
    min_inliers: int = 40,
    K=None,
    mask_uint8=None,
):
    """sessions: ("loop1", "loop2", ...).  S: per-session dict (cf. ae.build) carrying the keyframe poses and the frame <-> keyframe mapping (`pose`, `t`).  F_images[s]: list of images (BGR uint8).
    cameras_per_session[s]: list of 4x4 world <- camera poses, same length as F_images[s].  image_frames[s]: the radar KEYFRAME INDEX for each image (how the image attaches to the fusion state).
    -> list of Edge in SE(2) with huge translation sigma and tight rotation sigma, suitable for `optimise_fields` as additional inter-session edges.
    """
    assert K is not None
    sr = float(np.radians(sr_deg))
    out = []
    names = list(sessions)
    for ia, A in enumerate(names):
        cA = np.array([c[:3, 3] for c in cameras_per_session[A]])
        fA = np.array([c[:3, 2] for c in cameras_per_session[A]])
        for ib, B in enumerate(names):
            if ib == ia:
                continue
            for j in range(0, len(cameras_per_session[B]), step):
                Tb = cameras_per_session[B][j]
                d = np.linalg.norm(cA - Tb[:3, 3], axis=1)
                cosh = fA @ Tb[:3, 2]
                cand = np.nonzero((d < max_dist_m) & (cosh > np.cos(np.radians(max_head_deg))))[0]
                if len(cand) == 0:
                    continue
                i = int(cand[np.argmin(d[cand])])
                yaw, n_inl = essential_rotation(
                    F_images[A][i], F_images[B][j], K, mask_uint8, min_inliers
                )
                if yaw is None:
                    continue
                out.append(
                    Edge(
                        ia,
                        int(image_frames[A][i]),
                        ib,
                        int(image_frames[B][j]),
                        np.array([0.0, 0.0, yaw]),
                        st,
                        sr,
                    )
                )
    return out
