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
