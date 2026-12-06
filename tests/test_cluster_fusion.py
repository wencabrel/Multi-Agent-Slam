import numpy as np

from core.fusion.cluster_fusion import fused_shifts
from core.uncertainty.propagation import (
    fuse_information,
    lever_arm_covariance,
    pose_sigma_from_anchors,
)
from core.uncertainty.radar_fim import RadarNoise, cluster_covariance, point_covariances


def test_information_fusion_weights_the_tighter_estimate():
    x, S = fuse_information(
        [np.array([0.0, 0.0]), np.array([1.0, 0.0])], [np.eye(2) * 0.01, np.eye(2) * 1.0]
    )
    assert x[0] < 0.02 and S[0, 0] < 0.01


def test_point_covariance_is_range_and_cross_range():
    xyz = np.array([[10.0, 0.0, 0.0]])
    C = point_covariances(
        xyz, np.array([30.0]), RadarNoise(sigma_r=(0.1,) * 3, sigma_t=(0.2,) * 3)
    )[0]
    assert np.allclose(np.diag(C), [0.01, 0.04, 0.04])


def test_cluster_covariance_shrinks_with_points_and_persistence():
    C = np.tile(np.eye(3) * 0.01, (50, 1, 1))
    n = RadarNoise(floor_m=0.0)
    assert cluster_covariance(C[:10], 1.0, n)[0, 0] > cluster_covariance(C, 1.0, n)[0, 0]
    assert cluster_covariance(C, 0.4, n)[0, 0] > cluster_covariance(C, 1.0, n)[0, 0]


def test_pose_sigma_grows_with_steps_from_the_anchor():
    sp, sh = pose_sigma_from_anchors(10, np.array([0]), (0.1, 0.01), (1.0, 0.02))
    assert sp[0] < sp[5] < sp[9] and sh[0] < sh[9]


def test_lever_arm_adds_cross_direction_only():
    C = lever_arm_covariance(0.0, 0.1, np.array([10.0, 0.0]))
    assert np.allclose(C, [[0, 0], [0, 1.0]])


def test_fused_shifts_move_the_loose_cluster_most():
    xa, xb = np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]])
    sa, sb = fused_shifts(
        xa, np.array([np.eye(2) * 1.0]), xb, np.array([np.eye(2) * 0.01]), np.array([[0, 0]]), "fim"
    )
    assert abs(sa[0, 0]) > 0.9 and abs(sb[0, 0]) < 0.02
    ua, ub = fused_shifts(
        xa,
        np.array([np.eye(2) * 1.0]),
        xb,
        np.array([np.eye(2) * 0.01]),
        np.array([[0, 0]]),
        "uniform",
    )
    assert np.allclose(ua, [[0.5, 0]]) and np.allclose(ub, [[-0.5, 0]])
