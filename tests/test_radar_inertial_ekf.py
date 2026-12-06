import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

_s = importlib.util.spec_from_file_location(
    "ekf", Path(__file__).resolve().parents[1] / "experiments/phase65/radar_inertial_ekf.py"
)
ekf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ekf)
rio = ekf.rio


def _simulate(bias, speed=1.5, dt=0.01, seed=0):
    """two laps of a 30 x 20 m rectangle (smoothed corners), roll / pitch wobble, IMU with a constant gyro bias, radar Doppler velocity with noise"""
    rng = np.random.default_rng(seed)
    corners = np.array([[0, 0], [30, 0], [30, 20], [0, 20], [0, 0]], float)
    path = np.concatenate(
        [
            np.linspace(
                corners[k],
                corners[k + 1],
                int(np.linalg.norm(corners[k + 1] - corners[k]) / (speed * dt)),
            )
            for k in range(4)
        ]
        * 2
    )
    k = np.ones(100) / 100
    pad = np.pad(path, ((50, 50), (0, 0)), mode="edge")
    path = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(2)], 1)
    t = np.arange(len(path)) * dt
    pos = np.c_[path, np.zeros(len(t))]
    vel = np.gradient(pos, dt, axis=0)
    acc_w = np.gradient(vel, dt, axis=0)
    yaw = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    roll, pitch = np.radians(3) * np.sin(2 * np.pi * t / 5.0), np.radians(2) * np.sin(
        2 * np.pi * t / 7.0 + 1.0
    )
    R = Rot.from_euler("ZYX", np.c_[yaw, pitch, roll]).as_matrix()
    w_body = np.array(
        [Rot.from_matrix(R[i].T @ R[i + 1]).as_rotvec() / dt for i in range(len(t) - 1)]
    )
    w_body = np.vstack([w_body, w_body[-1]])
    a_body = np.einsum("nji,nj->ni", R, acc_w - ekf.GRAVITY)  # specific force in the body frame
    imu = {
        "imu_t": t,
        "imu_gyro": w_body + bias + rng.normal(0, 1e-3, w_body.shape),
        "imu_acc": a_body + rng.normal(0, 2e-2, a_body.shape),
        "imu_q": Rot.from_matrix(R).as_quat(),
    }
    tr = t[::7]
    idx = np.searchsorted(t, tr)
    v_r = np.einsum("nji,nj->ni", R[idx] @ rio.R_IC, vel[idx]) + rng.normal(
        0, 0.05, (len(tr), 3)
    )  # the radar's ego velocity in its own axes
    return imu, tr, v_r, R[idx] @ rio.R_IC, yaw[idx]


def test_standard_filter_observes_tilt_and_horizontal_gyro_biases_but_not_the_yaw():
    bias = np.array([0.012, -0.009, 0.0017])  # rad/s
    imu, tr, v_r, R_true, yaw_true = _simulate(bias)
    T, yaw_std, bgz, f = ekf.run(imu, tr, v_r)
    # gyro biases x, y: found from Doppler + gravity (the start value, the mean over the first 2 s, is off because the platform rotates)
    assert abs(f.bg[0] - bias[0]) < 2.5e-3 and abs(f.bg[1] - bias[1]) < 2.5e-3, (f.bg, bias)
    # tilt: the angle between the estimated and the true vertical axis stays small
    ang = np.degrees(np.arccos(np.clip((T[:, :3, 2] * R_true[:, :3, 2]).sum(1), -1, 1)))
    assert np.median(ang) < 1.0 and ang[len(ang) // 4 :].max() < 2.0, (np.median(ang), ang.max())
    # the yaw is NOT observable: its standard deviation never shrinks
    assert yaw_std[-1] >= 0.9 * yaw_std[0], (yaw_std[0], yaw_std[-1])
    assert f.updates > 0.9 * len(tr)
