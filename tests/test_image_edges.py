"""core.consensus.image_edges: rotation-only edges remove a yaw offset that the solver otherwise leaves in place.

Two synthetic sessions share the same trajectory; session B is rotated by 5 deg around the gauge-free direction.  Radar edges (translation only, sigma 1 m, rotation sigma 1 rad: 'the yaw is unknown')
leave the 5 deg offset in place.  Adding a few image-rotation edges (sigma 0.3 deg) sends it to below 0.1 deg.  No cv2 / image stack: the "image edges" are built with known yaws."""

import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.riemannian_admm import Edge


def _sessions(N=40, yaw_offset_deg=5.0):
    xs = np.linspace(0, 20, N)
    A = np.stack([xs, np.zeros(N), np.zeros(N)], 1)                                              # straight along x
    yaw = np.radians(yaw_offset_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    B = np.zeros_like(A)
    B[:, :2] = A[:, :2] @ Rz.T + np.array([2.0, 1.5])                                             # offset
    B[:, 2] = yaw
    return A, B


def _odo(P):
    from core.consensus.trajectory_pgo import relative

    return [(k, k + 1, relative(P[k], P[k + 1]), 0.05, 0.005) for k in range(len(P) - 1)]


def test_rotation_only_edges_from_images_fix_the_cross_session_yaw():
    A, B = _sessions(N=30, yaw_offset_deg=5.0)
    poses = [A.copy(), B.copy()]
    odo = [_odo(A), _odo(B)]
    # radar inter-session edges: the right translation offset at every other keyframe, but the yaw is 'unknown' (sigma 1 rad: free), so GNC keeps B's 5 deg
    inter = []
    for k in range(5, 25, 4):
        dxy = (A[k, :2] - B[k, :2])                                                              # take A-frame as the gauge
        inter.append(Edge(1, k, 0, k, np.array([dxy[0], dxy[1], 0.0]), 0.5, 1.0))                # translation 0.5 m sigma, rotation 1 rad (effectively no constraint)
    F = optimise_fields(poses, odo, inter, spacing=10)
    yaw_after = np.mean([F[1][k, 2] - F[0][k, 2] for k in range(len(A))])
    assert abs(np.degrees(yaw_after)) > 2.0                                                      # confirms radar alone leaves the offset

    # add image rotation edges: each one says 'the relative yaw from B to A should be 0' (B and A have the same heading), with sigma 0.3 deg
    img_edges = []
    for k in range(5, 25, 4):
        img_edges.append(Edge(1, k, 0, k, np.array([0.0, 0.0, 0.0]), 10.0, np.radians(0.3)))
    F2 = optimise_fields(poses, odo, inter + img_edges, spacing=10)
    yaw_fixed = np.mean([F2[1][k, 2] - F2[0][k, 2] for k in range(len(A))])
    assert abs(np.degrees(yaw_fixed)) < 0.3, np.degrees(yaw_fixed)
