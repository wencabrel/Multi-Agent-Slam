import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("rio", Path(__file__).resolve().parents[1] / "experiments/phase65/radar_inertial_odometry.py")
rio = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rio)


def _drive(bias_deg_s: float, dt: float = 0.1, speed: float = 1.5):
    """a vehicle drives two laps of a 70 x 45 m rectangle (rounded corners) between walls; returns what the estimator needs, with the gyro carrying a constant z bias"""
    rng = np.random.default_rng(0)
    corners = np.array([[0, 0], [70, 0], [70, 45], [0, 45], [0, 0]], float)
    path = np.concatenate([np.linspace(corners[k], corners[k + 1], int(np.linalg.norm(corners[k + 1] - corners[k]) / (speed * dt))) for k in range(4)] * 2)
    # smooth the polyline so the heading changes gradually
    k = np.ones(25) / 25
    pad = np.pad(path, ((12, 12), (0, 0)), mode="edge")
    path = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(2)], 1)
    t = np.arange(len(path)) * dt
    vel = np.gradient(path, dt, axis=0)
    yaw = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    R = rio._rz(yaw)
    # static walls: points on the lines x = -6, x = 76, y = -6, y = 51 and a pillar row inside the loop
    wall = np.concatenate([np.stack([np.full(400, -6.0), rng.uniform(-6, 51, 400)], 1), np.stack([np.full(400, 76.0), rng.uniform(-6, 51, 400)], 1),
                           np.stack([rng.uniform(-6, 76, 400), np.full(400, -6.0)], 1), np.stack([rng.uniform(-6, 76, 400), np.full(400, 51.0)], 1),
                           np.stack([np.full(120, 35.0), rng.uniform(15, 30, 120)], 1)])
    wall3 = np.concatenate([wall, np.zeros((len(wall), 1))], 1)
    static = []
    for f in range(len(t)):
        d = wall3 - np.append(path[f], 0.0)
        near = d[np.linalg.norm(d[:, :2], axis=1) < 25.0]
        static.append(near @ R[f])                                              # sensor frame: R^T (w - p)
    v_body = np.einsum("nji,nj->ni", R, np.concatenate([vel, np.zeros((len(t), 1))], 1))
    rate = np.gradient(yaw, dt)
    gyro = np.stack([np.zeros(len(t)), np.zeros(len(t)), rate + np.radians(bias_deg_s)], 1) @ rio.R_IC.T   # IMU frame: the z axis is the vertical one
    imu = {"imu_t": t, "imu_gyro": gyro}
    return imu, t, v_body, static, R


def test_heading_integrates_the_gyro_minus_the_bias():
    imu, t, v, static, R = _drive(0.1)
    h0 = rio.gyro_heading(imu, t, R, 0.0)
    hb = rio.gyro_heading(imu, t, R, np.radians(0.1))
    # without the bias removed the heading is wrong by bias * time, with it removed it is the true heading
    true = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    assert abs((h0 - (true - true[0]))[-1] - np.radians(0.1) * (t[-1] - t[0])) < 1e-2
    assert np.abs(hb - (true - true[0])).max() < 1e-2


def test_the_map_cost_finds_the_gyro_bias_without_any_reference():
    for bias in (0.12, -0.08):
        imu, t, v, static, R = _drive(bias)
        b, curve = rio.estimate_gyro_bias(imu, t, v, static, R, search_deg_s=(-0.3, 0.3))
        assert abs(b - bias) < 0.02, (bias, b)
        cells = dict(curve)
        assert cells[min(cells, key=lambda x: abs(x - bias))] < cells[min(cells, key=lambda x: abs(x - (bias + 0.2)))]    # the right bias gives a sharper map than a wrong one
