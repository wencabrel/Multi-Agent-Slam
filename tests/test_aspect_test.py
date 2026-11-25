"""Unit tests for scripts/aspect_dependence_test.py (design: docs/design/aspect_dependence_test.md)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "aspect_dependence_test",
    Path(__file__).resolve().parents[1] / "scripts" / "aspect_dependence_test.py",
)
at = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(at)


def yaw_q(deg):
    h = np.radians(deg) / 2
    return np.array([[0.0, 0.0, np.sin(h), np.cos(h)]])


def test_quat_to_R_yaw90():
    R = at.quat_xyzw_to_R(yaw_q(90))[0]
    assert np.allclose(R, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)


def test_slerp_halfway_and_sign_flip():
    q = at.slerp(yaw_q(0), -yaw_q(90), np.array([0.5]))  # -q1 is the same rotation
    assert np.allclose(at.quat_xyzw_to_R(q)[0], at.quat_xyzw_to_R(yaw_q(45))[0], atol=1e-9)


def test_sensor_trajectory_forward_frame_and_velocity():
    # XT32 is left-backward-up: yaw(XT32)=+90 deg means the platform (body x) faces world +x.
    t = np.arange(0, 10, 0.1)
    xyz = np.stack([2.0 * t, np.zeros_like(t), np.zeros_like(t)], 1) + [500.0, 100.0, 0.0]
    q = np.repeat(yaw_q(90), len(t), 0)
    body_R_xt32 = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    st = at.SensorTrajectory(t, xyz, q, [500, 100, 0], body_R_xt32, np.eye(3), [0.07, 0, -0.1], 0.5)
    valid, R, p, v = st.at(np.array([3.05, 20.0]))
    assert valid.tolist() == [True, False]
    assert np.allclose(R[0], np.eye(3), atol=1e-9)
    assert np.allclose(p[0], [2 * 3.05 + 0.07, 0, -0.1], atol=1e-9)
    assert np.allclose(v[0], [2, 0, 0], atol=1e-9)


def test_sensor_trajectory_rejects_gaps():
    t = np.array([0.0, 0.1, 1.0, 1.1])
    q = np.repeat(yaw_q(0), 4, 0)
    st = at.SensorTrajectory(
        t, np.zeros((4, 3)), q, [0, 0, 0], np.eye(3), np.eye(3), [0, 0, 0], 0.5
    )
    assert st.at(np.array([0.05, 0.5, 1.05]))[0].tolist() == [True, False, True]


def test_doppler_sign_is_measured():
    rng = np.random.default_rng(0)
    vp = rng.normal(0, 5, 10000)
    cols = dict(dop=(-vp + rng.normal(0, 0.05, vp.size)).astype(np.float32), vpred=vp)
    m, res = at.doppler_model(cols)
    assert m["sign"] == -1.0
    assert m["sigma"] == pytest.approx(0.05, rel=0.1)
    cols["dop"] = (vp + rng.normal(0, 0.05, vp.size)).astype(np.float32)
    assert at.doppler_model(cols)[0]["sign"] == 1.0


def test_voxel_keys_roundtrip_negative():
    k = at.voxel_keys(np.array([-3.1, 5.0]), np.array([7.9, -0.1]), np.array([0.0, 1.0]), 2.0)
    ix, iy = at.key_ixy(k)
    assert ix.tolist() == [-2, 2] and iy.tolist() == [3, -1]


def test_aggregate_median_frames_bearing():
    keys = np.array([5, 5, 5, 5, 9, 9])
    frame = np.array([0, 0, 1, 2, 4, 4])
    val = np.array([1.0, 3.0, 2.0, 10.0, 7.0, 8.0])
    bear = np.array([0, 0, 0, 0, np.pi, np.pi])
    a = at.aggregate(keys, frame, val, bear)
    assert a["key"].tolist() == [5, 9]
    assert a["n"].tolist() == [4, 2]
    assert a["n_frames"].tolist() == [3, 1]
    assert a["median"].tolist() == [2.5, 7.5]
    c = at.bearing_cos(a, np.array([0]), a, np.array([1]))
    assert c[0] == pytest.approx(-1.0)


def test_r_cap_from_spec():
    assert at.r_cap_m(2.0, 0.44, 400) == pytest.approx(1 / np.tan(np.radians(0.44)))
    assert at.r_cap_m(4.0, 0.2, 300) == 300


def test_block_bootstrap_deterministic_and_covers():
    d = np.r_[np.full(50, 1.0), np.full(50, 3.0)]
    tiles = np.repeat(np.arange(20), 5)
    a = at.block_bootstrap_median(d, tiles, 200, 0)
    assert a == at.block_bootstrap_median(d, tiles, 200, 0)
    assert a[0] <= np.median(d) <= a[1] and a[2] == 20


def _setting(vox, k, main_ci, neg_ci, n=500):
    return dict(
        voxel_m=vox,
        k_sigma=k,
        main=dict(n_voxels=n, ci95=main_ci),
        negative_control=dict(n_voxels=n, ci95=neg_ci),
    )


def test_verdict_rules():
    ch = dict(voxel_m=2.0, k_sigma=3.0, min_voxels=200)
    pos = [_setting(2.0, 3.0, [0.2, 0.5], [-0.3, 0.1]), _setting(1.0, 3.0, [0.1, 0.4], [-0.2, 0.0])]
    assert at.verdict(dict(settings=pos), ch) == "POSITIVE"
    assert (
        at.verdict(dict(settings=[_setting(2.0, 3.0, [-0.1, 0.5], [-0.3, 0.1])]), ch) == "NEGATIVE"
    )
    assert at.verdict(dict(settings=[_setting(2.0, 3.0, [0.2, 0.5], [0.1, 0.3])]), ch).startswith(
        "INVALID"
    )
    mixed = [pos[0], _setting(4.0, 3.0, [-0.1, 0.3], [-0.2, 0.0])]
    assert at.verdict(dict(settings=mixed), ch).startswith("INCONCLUSIVE")
    small = [pos[0], _setting(4.0, 3.0, [-0.1, 0.3], [-0.2, 0.0], n=50)]
    assert at.verdict(dict(settings=small), ch) == "POSITIVE"
