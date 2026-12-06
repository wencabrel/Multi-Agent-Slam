"""Design: docs/design/map_optimizer.md

Explicit sky / background model (own algorithm).

Measured defect (NTU loop2, 2026-12-03): the radar map contains no sky, and the rasterizer paints black wherever no Gaussian covers a pixel.  Sky is 23 % of the pixels and 36 % of the total squared
error of the best radar-seeded 3DGS render (class PSNR 13.8 dB); in some views the whole sky renders as dark haze.  More Gaussians do not help (545 k Gaussians: train PSNR 15.7, down from 16.6).

The sky is at infinity, so its colour depends on the viewing direction only: a learned colour map over (azimuth, elevation) in the world frame, times a learned per-image gain (auto-exposure / cloud
brightness), composited BEHIND the Gaussians:   image = C_gaussians + (1 - alpha) * sky(direction),   alpha = the accumulated opacity of the Gaussians at the pixel.  The map is trained by the photometric
loss only where the Gaussians leave pixels uncovered, with a small total-variation prior so it stays smooth.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class SkyEnv(torch.nn.Module):
    def __init__(
        self,
        n_images: int,
        K,
        size,
        n_az: int = 144,
        n_el: int = 40,
        el_range_deg=(-20.0, 70.0),
        init: float = 0.7,
        device: str = "cuda",
    ):
        super().__init__()
        W, H = size
        self.n_az, self.n_el = n_az, n_el
        self.el0, self.el1 = float(np.radians(el_range_deg[0])), float(np.radians(el_range_deg[1]))
        self.grid = torch.nn.Parameter(
            torch.full((1, 3, n_el, n_az), float(np.log(init / (1 - init))), device=device)
        )  # colour logits
        self.log_gain = torch.nn.Parameter(torch.zeros(n_images, device=device))
        vs, us = torch.meshgrid(
            torch.arange(H, device=device).float(),
            torch.arange(W, device=device).float(),
            indexing="ij",
        )
        r = torch.stack(
            [
                (us - float(K[0, 2])) / float(K[0, 0]),
                (vs - float(K[1, 2])) / float(K[1, 1]),
                torch.ones_like(us),
            ],
            -1,
        )
        self.register_buffer(
            "rays", r / r.norm(dim=-1, keepdim=True)
        )  # [H, W, 3] unit rays, camera frame (OpenCV)

    def colors(self, R_wc: torch.Tensor, i: int) -> torch.Tensor:
        """[3, H, W] sky colour of image i; R_wc [3, 3] = world <- camera rotation (world: x forward, y left, z up)."""
        d = self.rays @ R_wc.T
        az = torch.atan2(d[..., 1], d[..., 0])
        el = torch.asin(d[..., 2].clamp(-1.0, 1.0))
        u = (az + np.pi) / (2 * np.pi) * self.n_az  # cell units
        v = (el - self.el0) / (self.el1 - self.el0) * self.n_el
        pad = 2  # wrap the azimuth seam
        g = torch.cat([self.grid[..., -pad:], self.grid, self.grid[..., :pad]], -1)
        gx = 2 * (u + pad) / (self.n_az + 2 * pad) - 1
        gy = 2 * v / self.n_el - 1
        s = F.grid_sample(
            g,
            torch.stack([gx, gy], -1)[None],
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )[0]
        return torch.sigmoid(s) * torch.exp(self.log_gain[i])

    def tv(self) -> torch.Tensor:
        return (self.grid[..., 1:, :] - self.grid[..., :-1, :]).abs().mean() + (
            self.grid[..., 1:] - self.grid[..., :-1]
        ).abs().mean()
