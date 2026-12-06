import cv2
import numpy as np

from core.rendering.pose_align import align_pose

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def _cam(yaw_deg, t):
    c = np.eye(4)
    c[:3, :3] = cv2.Rodrigues(np.array([0, np.radians(yaw_deg), 0.0]))[0]
    c[:3, 3] = t
    return c


def _wall_view(tex, cam_src, cam_t, plane_z=6.0):
    """image of a fronto-parallel wall z = plane_z (world) seen from cam_t, texture defined in the source view"""
    gx, gy = np.meshgrid(np.arange(640, dtype=np.float64), np.arange(480, dtype=np.float64))
    rays = np.stack([(gx - 320) / 500, (gy - 240) / 500, np.ones_like(gx)], -1) @ cam_t[:3, :3].T
    s = (plane_z - cam_t[2, 3]) / rays[..., 2]
    P = cam_t[:3, 3] + rays * s[..., None]
    pc = (P - cam_src[:3, 3]) @ cam_src[:3, :3]
    u, v = 500 * pc[..., 0] / pc[..., 2] + 320, 500 * pc[..., 1] / pc[..., 2] + 240
    return cv2.remap(tex, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)


def test_pose_alignment_recovers_a_perturbed_target_pose():
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur((rng.random((480, 640, 3)) * 255).astype(np.uint8), (0, 0), 1.5)
    src = _cam(0, [0, 0, 0])
    true = _cam(3.0, [0.4, 0.0, 0.6])
    target = _wall_view(tex, src, true)
    src_img = _wall_view(tex, src, src)
    depth = np.full((480, 640), 6.0, np.float32)
    init = _cam(
        -1.5, [1.4, 0.3, -0.5]
    )  # about 1.6 m and 4.5 deg off, like the registered cross-session pose
    got, n = align_pose(target, init, src_img, src, depth, np.ones((480, 640), bool), K)
    assert got is not None and n > 100
    assert np.linalg.norm(got[:3, 3] - true[:3, 3]) < 0.05
    dR = np.degrees(np.arccos(np.clip((np.trace(got[:3, :3].T @ true[:3, :3]) - 1) / 2, -1, 1)))
    assert dR < 0.3


def test_flow_refinement_removes_a_small_residual_pose_error():
    from core.rendering.pose_align import refine_by_flow

    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur((rng.random((480, 640, 3)) * 255).astype(np.uint8), (0, 0), 2.0)
    src = _cam(0, [0, 0, 0])
    true = _cam(1.0, [0.3, 0.05, 0.5])
    off = _cam(
        1.0 + 0.5, [0.3 + 0.10, 0.05, 0.5 - 0.06]
    )  # 0.12 m and 0.5 deg off: what PnP leaves behind
    target = _wall_view(tex, src, true)
    render = _wall_view(tex, src, off)
    depth = np.full(
        (480, 640), 6.0 - off[2, 3], np.float32
    )  # wall depth along the optical axis of the off camera (small tilt neglected by the test tolerance)
    got, r1, r0 = refine_by_flow(render, target, depth, off, K)
    assert got is not None and r1 < r0
    assert np.linalg.norm(got[:3, 3] - true[:3, 3]) < 0.04
    assert np.linalg.norm(got[:3, 3] - true[:3, 3]) < 0.5 * np.linalg.norm(off[:3, 3] - true[:3, 3])
