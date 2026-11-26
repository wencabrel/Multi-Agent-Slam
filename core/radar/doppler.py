"""Doppler ego-velocity (design: docs/design/doppler.md).

rrv_i = -u_i . v for static points (u_i unit direction in the sensor frame, v ego velocity,
positive Doppler = receding). Robust IRLS least squares, batched.
"""

from __future__ import annotations

import torch


def ego_velocity(
    points: torch.Tensor,
    valid: torch.Tensor | None = None,
    iters: int = 8,
    min_range: float = 1.0,
) -> torch.Tensor:
    """points [B, N, >=4] (x, y, z, rrv, ...), valid [B, N] bool -> v [B, 3] (sensor frame, m/s)."""
    xyz, rrv = points[..., :3], points[..., 3]
    r = xyz.norm(dim=-1)
    m = r > min_range
    if valid is not None:
        m = m & valid
    u = xyz / r.clamp_min(1e-6).unsqueeze(-1)
    w = m.float()
    eye = 1e-6 * torch.eye(3, device=points.device, dtype=points.dtype)
    v = torch.zeros(points.shape[0], 3, device=points.device, dtype=points.dtype)
    for _ in range(iters):
        a = u * w.unsqueeze(-1)
        v = torch.linalg.solve(
            a.transpose(1, 2) @ a + eye, a.transpose(1, 2) @ (-rrv * w).unsqueeze(-1)
        ).squeeze(-1)
        res = (-rrv - (u * v.unsqueeze(1)).sum(-1)).abs()
        s = 1.4826 * torch.nanmedian(res.masked_fill(~m, float("nan")), dim=1).values + 1e-3
        w = m.float() / torch.clamp(res / (2 * s.unsqueeze(-1)), min=1.0)
    return v


def translation_from_doppler(v: torch.Tensor, dt: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """t = -R (v dt): v [B,3], dt [B], R [B,3,3] -> [B,3] with x_{k+1} = R x_k + t."""
    return -(R @ (v * dt.unsqueeze(-1)).unsqueeze(-1)).squeeze(-1)
