"""core.map_optimizer.sky_env: a direction-dependent sky seen from cameras at many headings is learned, with no Gaussians at all (no rasterizer needed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _sky(d):  # a smooth ground-truth sky: brighter towards the horizon and towards one azimuth
    az = torch.atan2(d[..., 1], d[..., 0])
    el = torch.asin(d[..., 2].clamp(-1, 1))
    base = 0.85 - 0.5 * (el / 1.2).clamp(0, 1) + 0.08 * torch.cos(az)
    return torch.stack([base, base * 0.95, base * 0.9 + 0.05], 0)


def test_env_learns_a_direction_dependent_sky_and_wraps_the_azimuth_seam():
    from core.map_optimizer.sky_env import SkyEnv

    K = np.array([[332.0, 0, 333.0], [0, 332.0, 241.0], [0, 0, 1.0]])
    env = SkyEnv(24, K, (640, 480), device="cuda")
    Rs = []
    for k in range(
        24
    ):  # cameras every 15 degrees of heading, including across the +-180 degree seam; pitched up 15 degrees
        h, p = np.radians(15.0 * k), np.radians(15.0)
        Rz = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        cam_to_body = np.array(
            [[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]]
        )  # OpenCV camera axes -> body (x forward, y left, z up)
        Rs.append(torch.tensor(Rz @ Rx @ cam_to_body, dtype=torch.float32, device="cuda"))
    opt = torch.optim.Adam(
        [{"params": [env.grid], "lr": 0.01}, {"params": [env.log_gain], "lr": 0.002}]
    )  # the pipeline's settings (lr 0.05 oscillates)
    for it in range(1200):
        i = it % 24
        loss = (env.colors(Rs[i], i) - _sky(env.rays @ Rs[i].T)).abs().mean() + 0.01 * env.tv()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        mse = np.mean(
            [
                float(((env.colors(Rs[i], i) - _sky(env.rays @ Rs[i].T)) ** 2).mean())
                for i in range(24)
            ]
        )
    assert 10 * np.log10(1 / mse) > 30.0, mse
