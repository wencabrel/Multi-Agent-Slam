"""core/radar/doppler.py: robust ego-velocity on synthetic scenes."""

import pytest

torch = pytest.importorskip("torch")

from core.radar.doppler import ego_velocity, translation_from_doppler  # noqa: E402


def _scene(b=3, n=200, outlier=0.25, seed=0):
    g = torch.Generator().manual_seed(seed)
    xyz = torch.randn(b, n, 3, generator=g) * 20
    xyz[..., 0] = xyz[..., 0].abs() + 3
    v = torch.tensor([[8.0, 0.3, -0.1], [0.5, 0.0, 0.0], [-3.0, 1.0, 0.0]])[:b]
    u = xyz / xyz.norm(dim=-1, keepdim=True)
    rrv = -(u * v.unsqueeze(1)).sum(-1) + 0.05 * torch.randn(b, n, generator=g)
    k = int(outlier * n)
    rrv[:, :k] = 15 * torch.randn(b, k, generator=g)  # moving objects / ghosts
    return torch.cat([xyz, rrv.unsqueeze(-1)], -1), v


def test_recovers_velocity_with_outliers_and_sign_convention():
    pts, v = _scene()
    est = ego_velocity(pts)
    assert torch.allclose(est, v, atol=0.1)
    assert est[0, 0] > 0  # forward motion -> negative radial velocity ahead -> v_x > 0


def test_padding_excluded_and_batch_independent():
    pts, v = _scene(b=2, seed=1)
    pad = pts.clone()
    pad[:, -40:, 3] = 99.0  # junk in padded slots
    valid = torch.ones(2, 200, dtype=torch.bool)
    valid[:, -40:] = False
    assert torch.allclose(ego_velocity(pad, valid), v[:2], atol=0.1)
    assert torch.allclose(ego_velocity(pts[:1]), ego_velocity(pts)[:1], atol=1e-5)


def test_translation_from_doppler_matches_rigid_motion():
    v = torch.tensor([[10.0, 0.0, 0.0]])
    dt = torch.tensor([0.1])
    th = torch.tensor(0.02)
    R = torch.tensor([[[th.cos(), -th.sin(), 0], [th.sin(), th.cos(), 0], [0, 0, 1.0]]])
    t = translation_from_doppler(v, dt, R)
    x_k = torch.tensor([[[12.0, 3.0, 0.0]]])  # a static world point, sensor moved +1 m along x
    x_next = (x_k - torch.tensor([[[1.0, 0.0, 0.0]]])) @ R.transpose(1, 2)
    assert torch.allclose(x_k @ R.transpose(1, 2) + t.unsqueeze(1), x_next, atol=1e-6)
