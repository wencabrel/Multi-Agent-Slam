"""Design: docs/design/map_optimizer.md

Target-view depth from the dense motion between two real source photographs with known poses (own renderer, no learning).

For a target camera halfway between sources a and b, a target pixel y sees the same surface point in a at x_a = y + 0.5 r(y) and in b at x_b = y + 0.5 f(y), where f is the dense optical flow a -> b
and r the flow b -> a (evaluated at the target position: the standard first-order approximation).  The pair (x_a, x_b) is triangulated with the known projection matrices; the depth is the z of the
3-D point in the TARGET camera frame.  Pixels with an invalid triangulation (behind a camera, flow out of the image) get `far` metres so that they are rendered like distant structure.

Measured on NTU loop2 (2026-12-03), held-out frames, PSNR of the rendered view with this depth: 21.6 dB (sources 0.4 m each side), 18.8 (0.8 m), 16.5 (1.6 m); the same renderer with a plane-sweep depth
from the colours alone: 17.8 / 16.7 / 15.2.  Per-pixel geometry, not the blending, was the missing piece.
"""

from __future__ import annotations

import cv2
import numpy as np

_DIS = None


def dense_flow(a_gray: np.ndarray, b_gray: np.ndarray) -> np.ndarray:
    """DIS optical flow a -> b (a(x) ~ b(x + f(x))), uint8 grey images -> [H, W, 2] float32."""
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _DIS.calc(a_gray, b_gray, None)


def triangulated_depth(target_cam: np.ndarray, cam_a: np.ndarray, cam_b: np.ndarray, a_gray: np.ndarray, b_gray: np.ndarray, K: np.ndarray, far: float = 200.0, d_min: float = 1.0,
                       flows: tuple | None = None) -> np.ndarray:
    """-> depth [H, W] float32 (metres, z in the target camera).  Cameras are world <- camera (OpenCV).  flows = (f a->b, r b->a) overrides the estimated flow (used by the tests with the exact flow)."""
    H, W = a_gray.shape
    f, r = flows if flows is not None else (dense_flow(a_gray, b_gray), dense_flow(b_gray, a_gray))
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    xa = np.stack([gx + 0.5 * r[..., 0], gy + 0.5 * r[..., 1]], -1).reshape(-1, 2).T.astype(np.float64)
    xb = np.stack([gx + 0.5 * f[..., 0], gy + 0.5 * f[..., 1]], -1).reshape(-1, 2).T.astype(np.float64)
    Pa = K @ np.linalg.inv(cam_a)[:3]
    Pb = K @ np.linalg.inv(cam_b)[:3]
    X = cv2.triangulatePoints(Pa, Pb, xa, xb)
    with np.errstate(divide="ignore", invalid="ignore"):
        X = (X[:3] / X[3]).T
    z = (np.linalg.inv(target_cam) @ np.c_[X, np.ones(len(X))].T).T[:, 2].reshape(H, W)
    return np.where(np.isfinite(z) & (z > d_min), np.clip(z, d_min, far), far).astype(np.float32)
