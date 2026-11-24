"""Tests for core/geom/fov.py (cases from docs/design/fov_geometry.md)."""

import numpy as np
import pytest

from core.geom.fov import FovCone, cone_samples, in_cone, shared_fov_fraction, shared_fov_fractions

CONE = FovCone(hfov_rad=np.deg2rad(120.0), r_max=50.0)
RES = 0.25


def test_identical_pose_is_one():
    p = np.array([3.0, -7.0, 0.4])
    assert shared_fov_fraction(p, p, CONE, RES) == pytest.approx(1.0)


def test_opposite_headings_same_position_near_zero():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, np.pi])
    # 120 deg cones facing apart share only the apex.
    assert shared_fov_fraction(a, b, CONE, RES) < 1e-3


def test_sample_area_matches_exact_sector_area():
    s = cone_samples(CONE, RES)
    assert len(s) * RES**2 == pytest.approx(CONE.area, rel=0.01)


def _translation_fraction_reference(d: float, cone: FovCone) -> float:
    """B = A translated forward by d along the viewing axis. B's wedge lies inside A's
    wedge, so the intersection is B's wedge clipped by both disks; along a ray at angle
    theta from B's apex, A's circle is hit at t = -d cos(theta) + sqrt(R^2 - d^2 sin^2),
    which is <= R for |theta| <= 90 deg. Area = integral of t^2/2 over the wedge."""
    r, h = cone.r_max, 0.5 * cone.hfov_rad
    th = np.linspace(-h, h, 200001)
    t = -d * np.cos(th) + np.sqrt(r**2 - (d * np.sin(th)) ** 2)
    area = np.trapz(0.5 * t**2, th)
    return area / cone.area


@pytest.mark.parametrize("d", [0.0, 5.0, 20.0, 45.0])
def test_translation_along_axis_matches_polar_integral(d):
    got = shared_fov_fraction(np.zeros(3), np.array([d, 0.0, 0.0]), CONE, RES)
    assert got == pytest.approx(_translation_fraction_reference(d, CONE), abs=0.01)


def test_beyond_range_is_zero():
    got = shared_fov_fraction(np.zeros(3), np.array([2.1 * CONE.r_max, 0.0, np.pi]), CONE, RES)
    assert got == 0.0


def test_symmetry_same_cone_shape():
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = np.r_[rng.uniform(-20, 20, 2), rng.uniform(-np.pi, np.pi)]
        b = np.r_[rng.uniform(-20, 20, 2), rng.uniform(-np.pi, np.pi)]
        ab = shared_fov_fraction(a, b, CONE, RES)
        ba = shared_fov_fraction(b, a, CONE, RES)
        assert ab == pytest.approx(ba, abs=0.01)


def test_resolution_convergence():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([10.0, 15.0, 0.7])
    coarse = shared_fov_fraction(a, b, CONE, 1.0)
    fine = shared_fov_fraction(a, b, CONE, 0.5)
    assert abs(coarse - fine) < 0.02


def test_in_cone_angle_boundary_and_left_is_positive_y():
    pose = np.zeros(3)
    left = np.array([[np.cos(np.deg2rad(59)), np.sin(np.deg2rad(59))]]) * 10
    outside = np.array([[np.cos(np.deg2rad(61)), np.sin(np.deg2rad(61))]]) * 10
    assert in_cone(left, pose, CONE)[0]
    assert not in_cone(outside, pose, CONE)[0]
    # Rotating the pose by +90 deg (to face +y, i.e. left) must contain a point at +y.
    assert in_cone(np.array([[0.0, 10.0]]), np.array([0.0, 0.0, np.pi / 2]), CONE)[0]


def test_vectorized_matches_scalar():
    pa = np.array([[0, 0, 0], [1, 2, 0.3]], dtype=float)
    pb = np.array([[5, 0, 0.2], [1, 2, -2.0]], dtype=float)
    vec = shared_fov_fractions(pa, pb, CONE, 1.0)
    sca = [shared_fov_fraction(a, b, CONE, 1.0) for a, b in zip(pa, pb)]
    np.testing.assert_allclose(vec, sca)


@pytest.mark.parametrize("bad", [dict(hfov_rad=0.0, r_max=1.0), dict(hfov_rad=1.0, r_max=-1.0)])
def test_invalid_cone_raises(bad):
    with pytest.raises(ValueError):
        FovCone(**bad)
