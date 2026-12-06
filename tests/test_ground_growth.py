"""core.map_optimizer.growth: plane fit with a normal prior, Rodrigues rotation, bounded ground alignment."""

import numpy as np

from core.map_optimizer.growth import align_ground, fit_plane_ransac, rodrigues


def _plane_points(n=800, z0=0.0, tilt_deg=0.0, noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    p = np.stack([rng.uniform(-10, 10, n), rng.uniform(-10, 10, n), np.zeros(n)], 1)
    t = np.radians(tilt_deg)
    R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return p @ R.T + np.array([0, 0, z0]) + rng.normal(0, noise, (n, 3))


def test_fit_plane_ignores_outliers_and_walls():
    g = _plane_points(800, z0=-1.5)
    wall = np.stack(
        [
            np.full(300, 8.0),
            np.random.default_rng(1).uniform(-10, 10, 300),
            np.random.default_rng(2).uniform(0, 5, 300),
        ],
        1,
    )  # vertical structure
    n, d = fit_plane_ransac(np.concatenate([g, wall]))
    assert (
        n[2] > 0.99 and abs(d - 1.5) < 0.05
    )  # up-pointing ground plane z = -1.5: n.p + d = 0 -> d = 1.5


def test_rodrigues_maps_a_to_b():
    a = np.array([0, 0, 1.0])
    b = np.array([0.1, 0.05, 1.0])
    b /= np.linalg.norm(b)
    assert np.allclose(rodrigues(a, b) @ a, b, atol=1e-9)
    assert np.allclose(rodrigues(a, a), np.eye(3))


def test_align_ground_removes_height_bias_and_rejects_large_corrections():
    truth = _plane_points(800, z0=-1.0, seed=3)
    biased = truth + np.array([0, 0, -0.36])  # the near-field depth bias measured on cp
    pv, pr_ = fit_plane_ransac(biased), fit_plane_ransac(truth)
    out, (tilt, shift) = align_ground(biased, pv, pr_)
    assert abs(shift - 0.36) < 0.05 and abs(np.median(out[:, 2] - truth[:, 2])) < 0.05
    far = truth + np.array(
        [0, 0, -3.0]
    )  # beyond max_shift: left untouched (a wrong radar plane must not move the ground)
    out2, (_, shift2) = align_ground(far, fit_plane_ransac(far), pr_)
    assert shift2 == 0.0 and np.allclose(out2, far)
