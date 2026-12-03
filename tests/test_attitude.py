"""core/radar/attitude.py: gravity-aided attitude filter."""

import numpy as np

from core.radar.attitude import (
    GATE_DEFAULT,
    KP_DEFAULT,
    gravity_align,
    integrate_mahony,
)


def test_gravity_align_puts_measured_gravity_at_world_up():
    for g in ([0, 0, 9.81], [0.5, -0.3, 9.7], [1.0, 2.0, 9.5]):
        R = gravity_align(np.array(g, float))
        z = R @ (np.array(g, float) / np.linalg.norm(g))
        assert np.allclose(z, [0, 0, 1], atol=1e-10)
        assert abs(np.linalg.det(R) - 1.0) < 1e-10


def test_pure_gyro_integration_without_feedback_is_rigid():
    n = 100
    t = np.arange(n) / 100.0
    gyro = np.zeros((n, 3))
    gyro[:, 2] = 0.5  # 0.5 rad/s yaw
    acc = np.tile([0, 0, 9.81], (n, 1))
    R = integrate_mahony(t, gyro, acc, bias=np.zeros(3), kp=0.0)
    # 99 intervals of 0.01s at 0.5 rad/s = 0.495 rad about z
    th = 0.5 * (t[-1] - t[0])
    expect = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    assert np.allclose(R[-1], expect, atol=1e-6)


def test_feedback_converges_to_level_when_bias_present():
    n = 1000
    t = np.arange(n) / 100.0  # 100 Hz, 10 s
    bias = np.array([0.0, 0.05, 0.0])  # pitch bias 0.05 rad/s = 2.9°/s
    gyro = np.tile(bias, (n, 1))  # only bias, no real rotation
    acc = np.tile([0, 0, 9.81], (n, 1))  # body truly level
    # Without feedback: pitch grows to 0.5 rad after 10 s
    R_no = integrate_mahony(t, gyro, acc, bias=np.zeros(3), kp=0.0)
    from scipy.spatial.transform import Rotation
    pitch_no = Rotation.from_matrix(R_no[-1]).as_euler("zyx")[1]
    assert abs(pitch_no) > 0.3
    # With feedback: pitch stays bounded
    R_fb = integrate_mahony(t, gyro, acc, bias=np.zeros(3), kp=0.5, gate=0.5)
    pitch_fb = Rotation.from_matrix(R_fb[-1]).as_euler("zyx")[1]
    assert abs(pitch_fb) < 0.1


def test_feedback_does_not_disturb_yaw():
    # Pure yaw rotation + unbiased gravity reading: yaw should be identical to pure gyro result
    n = 500
    t = np.arange(n) / 100.0
    gyro = np.zeros((n, 3))
    gyro[:, 2] = 0.2
    acc = np.tile([0, 0, 9.81], (n, 1))
    from scipy.spatial.transform import Rotation
    R_no = integrate_mahony(t, gyro, acc, bias=np.zeros(3), kp=0.0)
    R_fb = integrate_mahony(t, gyro, acc, bias=np.zeros(3), kp=0.5, gate=0.1)
    yaw_no = Rotation.from_matrix(R_no[-1]).as_euler("zyx")[0]
    yaw_fb = Rotation.from_matrix(R_fb[-1]).as_euler("zyx")[0]
    assert abs(yaw_no - yaw_fb) < 1e-3  # feedback is tilt-only


def test_cruise_mode_activates_only_above_speed_threshold():
    """Cruise kp fires only when speed > SPEED_MIN_CRUISE AND motion is smooth."""
    n = 2000
    t = np.arange(n) / 200.0  # 200 Hz, 10 s
    bias = np.array([0.0, 0.05, 0.0])
    gyro = np.tile(bias, (n, 1))
    acc = np.tile([0, 0, 9.81], (n, 1))
    from core.radar.attitude import SPEED_MIN_CRUISE, integrate_mahony
    # Low speed -> cruise disabled -> bias drift accumulates
    speed_slow = np.full(n, 1.0)
    R_slow = integrate_mahony(t, gyro, acc, bias=np.zeros(3), kp=0.0, speed=speed_slow)
    from scipy.spatial.transform import Rotation
    pitch_slow = Rotation.from_matrix(R_slow[-1]).as_euler("zyx")[1]
    assert abs(pitch_slow) > 0.3
    # High speed -> cruise fires -> pitch drift suppressed
    speed_fast = np.full(n, SPEED_MIN_CRUISE + 2.0)
    R_fast = integrate_mahony(t, gyro, acc, bias=np.zeros(3), kp=0.0, speed=speed_fast)
    pitch_fast = Rotation.from_matrix(R_fast[-1]).as_euler("zyx")[1]
    assert abs(pitch_fast) < 0.05


def test_cruise_requires_smooth_motion_not_just_high_speed():
    """Fast but turning (large gyro magnitude) does not qualify as cruise."""
    n = 2000
    t = np.arange(n) / 200.0
    gyro = np.tile([0.0, 0.05, 0.3], (n, 1))  # 0.3 rad/s yaw = turning
    acc = np.tile([0, 0, 9.81], (n, 1))
    speed_fast = np.full(n, 10.0)
    from core.radar.attitude import integrate_mahony
    R = integrate_mahony(t, gyro, acc, bias=np.zeros(3), kp=0.0, speed=speed_fast)
    from scipy.spatial.transform import Rotation
    body_up = R[-1].T @ np.array([0, 0, 1.0])
    # cruise suppressed by high gyro -> body_up drifts in xy (gravity drifts from world-z)
    tilt_angle = np.arccos(body_up[2])
    assert tilt_angle > 0.3


def test_causal_lowpass_keeps_gravity_and_removes_gait_accelerations():
    from core.radar.attitude import causal_lowpass

    rate = 200.0
    t = np.arange(0, 20, 1 / rate)
    g = np.array([0.0, 0.0, 9.81])
    gait = 2.5 * np.sin(2 * np.pi * 2.0 * t)[:, None] * np.array([1.0, 0.3, 0.5])      # 2 Hz walking accelerations, +-2.5 m/s^2
    acc = g + gait
    out = causal_lowpass(acc, rate, 1.0)[int(5 * rate):]
    assert np.abs(out - g).max() < 0.5                                                  # gravity direction survives
    assert np.abs(acc[int(5 * rate):] - g).max() > 2.0                                  # the raw signal does not
    assert np.allclose(causal_lowpass(np.tile(g, (50, 1)), rate, 1.0)[0], g * (1 / (1 * rate + 1)), atol=1e-9)   # causal: the first sample depends only on itself
