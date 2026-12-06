import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location(
    "rio", Path(__file__).resolve().parents[1] / "experiments/phase65/radar_inertial_odometry.py"
)
rio = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rio)


def _drive(bias_deg_s: float, dt: float = 0.1, speed: float = 1.5):
    """a vehicle drives two laps of a 70 x 45 m rectangle (rounded corners) between walls; returns what the estimator needs, with the gyro carrying a constant z bias"""
    rng = np.random.default_rng(0)
    corners = np.array([[0, 0], [70, 0], [70, 45], [0, 45], [0, 0]], float)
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
    # smooth the polyline so the heading changes gradually
    k = np.ones(25) / 25
    pad = np.pad(path, ((12, 12), (0, 0)), mode="edge")
    path = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(2)], 1)
    t = np.arange(len(path)) * dt
    vel = np.gradient(path, dt, axis=0)
    yaw = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    R = rio._rz(yaw)
    # static walls: points on the lines x = -6, x = 76, y = -6, y = 51 and a pillar row inside the loop
    wall = np.concatenate(
        [
            np.stack([np.full(400, -6.0), rng.uniform(-6, 51, 400)], 1),
            np.stack([np.full(400, 76.0), rng.uniform(-6, 51, 400)], 1),
            np.stack([rng.uniform(-6, 76, 400), np.full(400, -6.0)], 1),
            np.stack([rng.uniform(-6, 76, 400), np.full(400, 51.0)], 1),
            np.stack([np.full(120, 35.0), rng.uniform(15, 30, 120)], 1),
        ]
    )
    wall3 = np.concatenate([wall, np.zeros((len(wall), 1))], 1)
    static = []
    for f in range(len(t)):
        d = wall3 - np.append(path[f], 0.0)
        near = d[np.linalg.norm(d[:, :2], axis=1) < 25.0]
        static.append(near @ R[f])  # sensor frame: R^T (w - p)
    v_body = np.einsum("nji,nj->ni", R, np.concatenate([vel, np.zeros((len(t), 1))], 1))
    rate = np.gradient(yaw, dt)
    gyro = (
        np.stack([np.zeros(len(t)), np.zeros(len(t)), rate + np.radians(bias_deg_s)], 1)
        @ rio.R_IC.T
    )  # IMU frame: the z axis is the vertical one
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
        assert (
            cells[min(cells, key=lambda x: abs(x - bias))]
            < cells[min(cells, key=lambda x: abs(x - (bias + 0.2)))]
        )  # the right bias gives a sharper map than a wrong one


def _radar_frame(v_true, n=300, elev_spread_deg=0.0, noise=0.05, seed=0):
    """one synthetic radar frame of static points seen with ego velocity v_true: Doppler = -(u . v) + noise"""
    rng = np.random.default_rng(seed)
    az = rng.uniform(-60, 60, n) * np.pi / 180
    el = rng.normal(0, elev_spread_deg, n) * np.pi / 180
    r = rng.uniform(5, 80, n)
    xyz = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], 1)
    u = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    vel = -(u @ v_true) + rng.normal(0, noise, n)
    return {
        "xyz": xyz.astype(np.float32),
        "velocity": vel.astype(np.float32),
        "offsets": np.array([0, n]),
    }


def test_ground_robot_prior_fixes_the_unobservable_vertical_velocity_and_lets_good_geometry_win():
    v_true = np.array([1.5, 0.05, 0.0])
    # all points in the horizontal plane (elevation spread 0.1 deg): the vertical velocity is unobservable, the free fit returns noise
    err_free, err_prior, vz_free, vz_prior = [], [], [], []
    for seed in range(20):
        fr = _radar_frame(v_true, elev_spread_deg=0.1, noise=0.1, seed=seed)
        vf, vp = rio.ego_velocities(fr)[0], rio.ego_velocities_prior(fr)[0]
        err_free.append(np.linalg.norm(vf[:2] - v_true[:2]))
        err_prior.append(np.linalg.norm(vp[:2] - v_true[:2]))
        vz_free.append(abs(vf[2]))
        vz_prior.append(abs(vp[2]))
    assert (
        np.median(vz_prior) < 0.1 < np.median(vz_free)
    )  # the prior keeps the vertical component physical where the data cannot determine it
    assert np.median(err_prior) <= np.median(
        err_free
    )  # and the forward / lateral estimate is not worse
    # well-conditioned geometry (wide elevation spread) with a real vertical speed: the data must win over the prior
    fr = _radar_frame(np.array([1.5, 0.3, 0.4]), elev_spread_deg=15.0, noise=0.02, seed=1)
    vp = rio.ego_velocities_prior(fr)[0]
    assert abs(vp[2] - 0.4) < 0.12 and abs(vp[1] - 0.3) < 0.12, vp
    # the static points returned are the same inliers as the free fit
    s1, s2 = [], []
    rio.ego_velocities(fr, s1)
    rio.ego_velocities_prior(fr, s2)
    assert len(s1[0]) == len(s2[0])


def test_the_mounting_pitch_is_recovered_from_radar_and_imu_alone_and_removes_the_vertical_leak():
    imu, t, v_body, static, R = _drive(
        0.0
    )  # a drive on level ground: body velocity has no vertical part
    zero = rio.estimate_mount_pitch(R, v_body)
    assert abs(np.degrees(zero)) < 0.05  # nothing mounted at an angle: nothing found
    for p_deg in (3.0, -2.0):
        p = np.radians(p_deg)
        Ry = np.array([[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]])
        v_radar = (
            v_body @ Ry
        )  # the radar's axes are pitched by p: what it measures in its own frame
        leak = np.einsum("nij,nj->ni", R, v_radar)[:, 2]
        assert (
            abs(leak.mean()) > 0.04
        )  # without the calibration the height drifts: 1.5 m/s * sin(3 deg) = 0.08 m/s
        est = rio.estimate_mount_pitch(R, v_radar)
        assert abs(np.degrees(est) - p_deg) < 0.2, (p_deg, np.degrees(est))
        fixed = np.einsum("nij,nj->ni", rio.apply_mount_pitch(R, est), v_radar)[:, 2]
        assert abs(fixed.mean()) < 0.005 and np.abs(fixed).max() < 0.02  # the vertical leak is gone


def test_heading_choice_keeps_the_imu_heading_when_it_is_good_and_takes_the_bias_fix_when_it_drifts():
    imu, t, v, static, R = _drive(0.1)
    yaw0 = np.arctan2(R[0, 1, 0], R[0, 0, 0])
    tilt = rio._rz(-np.arctan2(R[:, 1, 0], R[:, 0, 0])) @ R
    fixed = (
        rio._rz(yaw0 + rio.gyro_heading(imu, t, R, np.radians(0.1))) @ tilt
    )  # bias removed: the true heading
    drift = (
        rio._rz(yaw0 + rio.gyro_heading(imu, t, R, 0.0)) @ tilt
    )  # the raw gyro heading drifts 0.1 deg/s
    assert (
        rio.choose_heading(drift, fixed, static, v, t)[0] == "bias"
    )  # the drifting IMU heading loses
    assert (
        rio.choose_heading(R, drift, static, v, t)[0] == "imu"
    )  # a good IMU heading against a wrongly corrected one is kept


def test_heading_cv_keeps_a_good_imu_heading_and_repairs_a_drifting_one():
    imu, t, v, static, R = _drive(0.1)
    true = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    drifting = rio._rz(np.radians(0.1) * (t - t[0])) @ R  # an IMU heading that drifts 0.1 deg/s
    Rb, info = rio.choose_heading_cv(imu, t, v, static, drifting)
    err = np.degrees(np.unwrap(np.arctan2(Rb[:, 1, 0], Rb[:, 0, 0])) - true)
    assert info["heading"] != "imu" and np.abs(err - err[0]).max() < 2.0, (
        info,
        np.abs(err - err[0]).max(),
    )
    Rg, info_g = rio.choose_heading_cv(
        imu, t, v, static, R
    )  # the IMU heading is already the true one: whatever is chosen must stay on it
    err_g = np.degrees(np.unwrap(np.arctan2(Rg[:, 1, 0], Rg[:, 0, 0])) - true)
    assert np.abs(err_g - err_g[0]).max() < 2.0, (info_g, np.abs(err_g - err_g[0]).max())
