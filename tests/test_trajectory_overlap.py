"""Tests for core/geom/trajectory_overlap.py."""

import numpy as np
import pytest

from core.geom.fov import FovCone
from core.geom.trajectory_overlap import (
    directional_overlap,
    fit_se2,
    geodetic_to_enu,
    interp_positions,
    keyframes_by_distance,
    nearest_neighbors,
    yaw_from_quat_xyzw,
)

CONE = FovCone(hfov_rad=np.deg2rad(120.0), r_max=120.0)


def _line(n=200, step=1.0, yaw=0.0, offset=(0.0, 0.0)):
    s = np.arange(n) * step
    xy = np.stack([np.cos(yaw) * s, np.sin(yaw) * s], 1) + np.asarray(offset)
    return np.c_[xy, np.full(n, yaw)]


def test_enu_origin_and_small_offsets():
    lat0, lon0 = 1.3483, 103.6831  # NTU campus area (only needs to be a real lat/lon)
    assert np.allclose(geodetic_to_enu(lat0, lon0, 10.0, lat0, lon0, 10.0), 0.0, atol=1e-6)
    # 1e-4 deg north ~ 11.06 m near the equator (meridian arc: 110.574 km/deg at lat 0,
    # 110.575 at lat ~1.3), no east component.
    e, n, u = geodetic_to_enu(lat0 + 1e-4, lon0, 10.0, lat0, lon0, 10.0)
    assert abs(e) < 1e-6 and n == pytest.approx(11.0575, abs=0.01) and abs(u) < 0.01
    # 1e-4 deg east ~ 111.32 km/deg * cos(lat) * 1e-4.
    e, n, u = geodetic_to_enu(lat0, lon0 + 1e-4, 10.0, lat0, lon0, 10.0)
    assert e == pytest.approx(11.1319 * np.cos(np.deg2rad(lat0)), abs=0.01) and abs(n) < 1e-3
    # Altitude maps to Up.
    assert geodetic_to_enu(lat0, lon0, 15.0, lat0, lon0, 10.0)[2] == pytest.approx(5.0, abs=1e-6)


def test_yaw_from_quat():
    for yaw in [0.0, 0.5, -2.0, 3.0]:
        q = np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])
        assert yaw_from_quat_xyzw(q) == pytest.approx(yaw)


def test_keyframes_by_distance_ignores_stops():
    xy = np.r_[np.zeros((100, 2)), _line(11, 1.0)[:, :2]]  # 100 stationary poses, then 10 m
    kf = keyframes_by_distance(xy, 2.0)
    assert len(kf) == 6  # 0, 2, 4, 6, 8, 10 m
    assert kf[0] == 0


def test_fit_se2_recovers_known_transform():
    rng = np.random.default_rng(1)
    src = rng.uniform(-100, 100, (50, 2))
    th, t = 0.7, np.array([12.0, -3.0])
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    fit = fit_se2(src, src @ rot.T + t)
    assert fit.theta == pytest.approx(th)
    np.testing.assert_allclose(fit.trans, t, atol=1e-9)
    assert fit.residuals.max() < 1e-9


def test_fit_se2_never_reflects():
    src = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    fit = fit_se2(src, src * np.array([1.0, -1.0]))  # a mirror image
    assert np.linalg.det(fit.rot) == pytest.approx(1.0)


def test_interp_positions_and_gaps():
    t = np.array([0.0, 1.0, 2.0, 10.0])
    xy = np.array([[0, 0], [1, 0], [2, 0], [10, 0]], dtype=float)
    q, ok = interp_positions(np.array([0.5, 1.5, 5.0, -1.0, 11.0]), t, xy, max_gap=1.5)
    np.testing.assert_allclose(q[:2, 0], [0.5, 1.5])
    assert ok.tolist() == [True, True, False, False, False]


def test_nearest_neighbors_matches_bruteforce():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(300, 2)), rng.normal(size=(70, 2))
    d, i = nearest_neighbors(a, b, chunk=64)
    full = np.linalg.norm(a[:, None] - b[None], axis=-1)
    np.testing.assert_array_equal(i, full.argmin(1))
    np.testing.assert_allclose(d, full.min(1))


def test_self_overlap_is_full():
    kf = _line()
    r = directional_overlap(kf, kf, 10.0, CONE, 2.0)
    assert r.spatial == 1.0 and r.median_shared_fov == pytest.approx(1.0)


def test_far_copy_overlap_is_zero():
    r = directional_overlap(_line(), _line(offset=(0.0, 5000.0)), 10.0, CONE, 2.0)
    assert r.spatial == 0.0 and np.isnan(r.median_shared_fov)
    assert not r.passes(0.2, 0.2)


def test_reverse_traversal_has_spatial_but_no_fov():
    a = _line()
    b = a[::-1].copy()
    b[:, 2] = np.pi  # same road, opposite direction
    r = directional_overlap(a, b, 10.0, CONE, 2.0)
    assert r.spatial == 1.0
    assert np.allclose(np.abs(r.heading_delta), np.pi)
    assert r.median_shared_fov < 0.05
    assert not r.passes(0.2, 0.2)


def test_partial_overlap_fraction():
    a = _line(200)  # x in [0, 199]
    b = _line(100, offset=(150.0, 0.0))  # x in [150, 249]
    r = directional_overlap(a, b, 10.0, CONE, 2.0)
    # A poses with x >= 140 are within 10 m of B's first pose: 60 of 200.
    assert r.spatial == pytest.approx(60 / 200)


# --------------------------------------------------------------------- area coverage

from core.geom.trajectory_overlap import common_grid, coverage_grid, shared_coverage  # noqa: E402

SMALL = FovCone(hfov_rad=np.deg2rad(120.0), r_max=30.0)


def _cov(*pose_sets, res=1.0):
    origin, shape = common_grid(list(pose_sets), SMALL.r_max, res)
    return [coverage_grid(p, SMALL, res, origin, shape) for p in pose_sets]


def test_coverage_single_pose_area_matches_sector():
    (c,) = _cov(np.array([[0.0, 0.0, 0.3]]), res=0.25)
    assert c.area_m2 == pytest.approx(SMALL.area, rel=0.02)


def test_coverage_identical_is_full_same_side():
    a = _line(100)
    ca, cb = _cov(a, a.copy())
    r = shared_coverage(ca, cb)
    assert r["shared_area"] == 1.0 and r["same_side"] == pytest.approx(1.0)


def test_coverage_reverse_traversal_shared_but_opposite():
    a = _line(200)  # driving +x along y = 0
    b = a[::-1].copy()
    b[:, 1] += 4.0  # other lane
    b[:, 2] = np.pi  # driving -x
    ca, cb = _cov(a, b)
    r = shared_coverage(ca, cb)
    # Nearest-keyframe shared FOV is ~0 for this pair (test above), but most of the
    # observed area is common and none of it is seen from the same side. Cells near the
    # road are seen head-on from opposite ends (opposite side); cells far to the side are
    # dominated by the shared lateral component (oblique).
    assert r["shared_area"] > 0.6
    assert r["same_side"] == 0.0
    near = np.zeros_like(ca.seen)
    yc = (np.arange(ca.seen.shape[1]) + 0.5) * ca.resolution + ca.origin[1]
    near[:, np.abs(yc - 2.0) < 3.0] = True
    ca.seen &= near
    cb.seen &= near
    assert shared_coverage(ca, cb)["opposite_side"] > 0.95


def test_coverage_far_apart_is_zero():
    ca, cb = _cov(_line(50), _line(50, offset=(0.0, 1000.0)))
    r = shared_coverage(ca, cb)
    assert r["shared_area"] == 0.0 and r["same_side"] is None


def test_coverage_requires_common_grid():
    (ca,) = _cov(_line(10))
    (cb,) = _cov(_line(10, offset=(500.0, 0.0)))
    with pytest.raises(ValueError):
        shared_coverage(ca, cb)


def test_sparse_coverage_equals_dense():
    from core.geom.trajectory_overlap import shared_sparse_coverage, sparse_coverage_grid

    rng = np.random.default_rng(3)
    pa = np.c_[rng.uniform(0, 80, (40, 2)), rng.uniform(-np.pi, np.pi, 40)]
    pb = np.c_[rng.uniform(20, 100, (30, 2)), rng.uniform(-np.pi, np.pi, 30)]
    origin, shape = common_grid([pa, pb], SMALL.r_max, 1.0)
    da, db = (coverage_grid(p, SMALL, 1.0, origin, shape) for p in (pa, pb))
    sa, sb = (sparse_coverage_grid(p, SMALL, 1.0, origin, shape, chunk=7) for p in (pa, pb))
    assert sa.area_m2 == da.area_m2 and sb.area_m2 == db.area_m2
    np.testing.assert_allclose(sa.view_sum, da.view_sum[da.seen], atol=1e-4)
    dense, sparse = shared_coverage(da, db), shared_sparse_coverage(sa, sb)
    for k in dense:
        assert sparse[k] == pytest.approx(dense[k], abs=1e-9), k
