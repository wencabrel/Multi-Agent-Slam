"""Design: docs/design/map_optimizer.md

Learned refinement of an image-based rendering (foliage and fine texture).

Measured (NTU, 2026-12-03): after pose alignment, hole filling and exposure matching the render of the cross-session views is 17.0 dB; 66 % of the squared error is foliage / textured pixels, 11 % road and sky,
and no rearrangement of the source pixels can pass ~20 dB (oracle).  The network below sees the rendering, the THREE source photographs warped into the target view at the rendered depth, and their visibility,
and predicts a residual to the rendering.  It never sees the target photograph at inference.  Trained on (render, real frame) pairs of sessions / route stretches disjoint from the evaluation stretch.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IN_CH = 3 + 9 + 3  # render, 3 warped sources, 3 visibility masks


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.SiLU(),
        nn.Conv2d(o, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.SiLU(),
    )


class RefineNet(nn.Module):
    def __init__(self, ch=(32, 64, 96, 128)):
        super().__init__()
        self.enc = nn.ModuleList()
        i = IN_CH
        for c in ch:
            self.enc.append(_block(i, c))
            i = c
        self.dec = nn.ModuleList([_block(ch[k] + ch[k + 1], ch[k]) for k in range(len(ch) - 1)])
        self.out = nn.Conv2d(ch[0], 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        """x [B, IN_CH, H, W] in [0, 1] (H, W divisible by 8) -> refined render [B, 3, H, W] = clamp(render + residual)"""
        skips = []
        h = x
        for k, e in enumerate(self.enc):
            h = e(h if k == 0 else F.avg_pool2d(h, 2))
            skips.append(h)
        for k in range(len(self.dec) - 1, -1, -1):
            h = F.interpolate(h, size=skips[k].shape[-2:], mode="bilinear", align_corners=False)
            h = self.dec[k](torch.cat([skips[k], h], 1))
        return (x[:, :3] + self.out(h)).clamp(0, 1)


def make_input(
    render_rgb: torch.Tensor, warps_rgb: torch.Tensor, vis: torch.Tensor
) -> torch.Tensor:
    """render_rgb [B, 3, H, W], warps_rgb [B, 3, 3, H, W] (3 sources), vis [B, 3, H, W] -> [B, IN_CH, H, W]"""
    return torch.cat([render_rgb, warps_rgb.flatten(1, 2), vis], 1)
