"""dense_seeds: pixel back-projection lands at the right world point, voxel_dedup keeps the highest-priority class per voxel."""

import numpy as np

from core.map_optimizer.dense_seeds import seeds_from_image, voxel_dedup


class _P:
    def __init__(self, H, W, d):
        import numpy as np

        self.depth = np.full((H, W), d, np.float32)
        self.valid = np.ones((H, W), bool)
        self.sky = np.zeros((H, W), bool)
        self.building = np.zeros((H, W), bool)
        self.road = np.zeros((H, W), bool)


def test_seeds_land_on_the_right_z_and_vary_with_pixel():
    K = np.array([[400.0, 0, 320.0], [0, 400.0, 240.0], [0, 0, 1.0]])
    d = np.zeros(5)
    world_cam = np.eye(4)                                     # identity camera: camera frame = world frame
    W, rgb, cls, fp = seeds_from_image(_P(480, 640, 10.0), world_cam, K, d, np.zeros((480, 640, 3), np.uint8))
    assert np.allclose(W[:, 2], 10.0)                         # depth -> z = 10 m
    # the leftmost/rightmost pixels land left/right of the camera
    x = W[:, 0]
    assert x.min() < -5.0 and x.max() > 5.0
    assert np.allclose(fp, 4 * 10.0 / 400.0)                 # footprint = stride * depth / fx


def test_voxel_dedup_keeps_radar_over_everything_in_the_same_voxel():
    p = np.array([[0.1, 0.1, 0.1], [0.11, 0.1, 0.1], [5.0, 0.0, 0.0]])
    c = np.array([3, 0, 2], np.uint8)                         # radar at index 0, other at 1, building at 2
    rgb = np.ones((3, 3), np.float32)
    xyz, rgb2, cls, fp2 = voxel_dedup(p, rgb, c, np.array([0.3, 0.1, 0.2], np.float32), voxel=0.5)
    assert len(xyz) == 2 and 3 in cls and 2 in cls


def test_sky_pixels_become_far_plane_seeds_and_invalid_far_pixels_are_clamped():
    K = np.array([[400.0, 0, 320.0], [0, 400.0, 240.0], [0, 0, 1.0]])
    P = _P(480, 640, 10.0)
    P.sky[:120] = True
    P.valid[:120] = False                                                   # sky is invalid for geometry
    P.valid[120:200] = False                                                # invalid non-sky (e.g. saturated far structure): depth is clamped
    P.depth[120:200] = 90.0
    W, rgb, cls, fp = seeds_from_image(P, np.eye(4), K, np.zeros(5), np.zeros((480, 640, 3), np.uint8))
    assert (cls == 4).any() and np.allclose(W[cls == 4][:, 2], 120.0)       # sky on the far plane
    far = (cls == 0) & (W[:, 2] > 15)
    assert far.any() and W[far][:, 2].max() <= 60.0 + 1e-3                  # clamped to [20, 60] m
    P2 = _P(480, 640, 40.0)                                                  # VALID depth beyond max_depth (30 m) must still get a seed, not be dropped
    W2, _, cls2, _ = seeds_from_image(P2, np.eye(4), K, np.zeros(5), np.zeros((480, 640, 3), np.uint8))
    assert len(W2) == (480 // 4) * (640 // 4) and np.allclose(W2[:, 2], 40.0)
    assert (cls != 4).sum() > 0 and np.isclose(W[(cls == 0) & (W[:, 2] < 15)][:, 2], 10.0).all()
