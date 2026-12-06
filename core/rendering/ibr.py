"""Design: docs/design/map_optimizer.md

Plane-sweep image-based renderer (own renderer; no Gaussian splatting, no training).

A novel view is rendered from a few real source photographs with known poses:
  1. depth of the target view by plane-sweep stereo over the SOURCE images only (the target image is never used): for each depth hypothesis (planes uniform in inverse depth) every
     target pixel is back-projected, projected into each source and sampled; the cost is the colour disagreement between the sources, box-filtered over a small window;
     the depth with the lowest cost wins (a sub-plane refinement by a parabola fit on the cost);
  2. the colour of the target pixel is a robust blend of the source colours sampled at that depth: sources that disagree with the consensus, that look from farther away or
     that do not see the point (outside their image, or on a masked region such as the car bonnet) get less or no weight.

Measured outcome (NTU loop2, held-out frames, sources one each side, 2026-12-03): with THIS module's plane-sweep depth the render scores 17.8 / 16.7 / 15.2 dB at 0.4 / 0.8 / 1.6 m gaps, i.e. no better than
averaging the sources; with the depth triangulated from the dense flow between the sources (core/rendering/flow_depth.py) it scores 21.4 / 18.7 / 16.3 / 14.3 dB at 0.4 / 0.8 / 1.6 / 3.2 m.  A colour-only
plane sweep is not accurate enough on these images (sky, road and foliage are weakly textured); `blend_at_depth` is the part that is used.

Why: the measured evidence (NTU loop2, 2026-12-03): a Gaussian-splatting map reached 17.4 dB on held-out views, while warping the two nearest real photos with optical flow reached
22.3 dB.  The real photos carry the texture; the renderer only has to move them correctly, which needs per-pixel geometry, not a fitted appearance model.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_INTERP = "bicubic"  # "bilinear" | "bicubic" | "mix" (see blend_at_depth)


def _ndc(u, v, W, H):
    return torch.stack([2.0 * u / (W - 1) - 1.0, 2.0 * v / (H - 1) - 1.0], -1)


def _subset_cost(col: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """col [S, 3, H, W], val [S, 1, H, W] -> [H, W]: the smallest mean-L1 colour difference over all PAIRS of sources that both see the point (0.5 if no pair does).
    A source looking at an occluder (near depth edges) disagrees with the others; taking the best pair ignores it, where a mean over all sources is pulled by it.
    """
    S = col.shape[0]
    best = torch.full(col.shape[2:], 0.5, device=col.device)
    for a in range(S):
        for b in range(a + 1, S):
            ok = (val[a, 0] > 0) & (val[b, 0] > 0)
            d = (col[a] - col[b]).abs().mean(0)
            best = torch.where(ok & (d < best), d, best)
    return best


@torch.no_grad()
def render_view(
    target_cam: np.ndarray,
    src_cams: list,
    src_imgs: torch.Tensor,
    K: np.ndarray,
    src_masks: torch.Tensor | None = None,
    d_min: float = 1.5,
    d_max: float = 150.0,
    n_planes: int = 96,
    win: int = 7,
    sharp: float = 0.04,
    return_depth: bool = False,
    mode: str = "robust",
):
    """target_cam: [4, 4] world <- camera (OpenCV).  src_cams: list of [4, 4].  src_imgs: [S, 3, H, W] float in [0, 1] (undistorted, intrinsics K).  src_masks: [S, H, W] bool, True = do not use
    this source pixel (e.g. the bonnet).  -> image [3, H, W] (and depth [H, W] if return_depth)."""
    dev = src_imgs.device
    S, _, H, W = src_imgs.shape
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    vs, us = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    rays = torch.stack(
        [(us - Kt[0, 2]) / Kt[0, 0], (vs - Kt[1, 2]) / Kt[1, 1], torch.ones_like(us)], -1
    )  # [H, W, 3], z = 1
    Tt = torch.tensor(target_cam, dtype=torch.float32, device=dev)
    Ts = torch.tensor(np.stack(src_cams), dtype=torch.float32, device=dev)
    # target camera -> source camera, for all sources: X_s = R X_t + t
    rel = torch.linalg.inv(Ts) @ Tt  # [S, 4, 4]
    R, t = rel[:, :3, :3], rel[:, :3, 3]
    ok_src = None
    if src_masks is not None:
        ok_src = (~src_masks).float()[:, None]  # [S, 1, H, W]
    inv_d = torch.linspace(1.0 / d_min, 1.0 / d_max, n_planes, device=dev)
    best_cost = torch.full((H, W), 1e9, device=dev)
    best_k = torch.zeros((H, W), dtype=torch.long, device=dev)
    costs = []  # kept for the sub-plane refinement (n_planes x H x W floats: small)
    pad = win // 2
    for k in range(n_planes):
        d = 1.0 / inv_d[k]
        P = rays * d  # [H, W, 3] target camera frame
        Xs = torch.einsum("sij,hwj->shwi", R, P) + t[:, None, None, :]  # [S, H, W, 3]
        z = Xs[..., 2]
        u = Xs[..., 0] / z.clamp_min(1e-3) * Kt[0, 0] + Kt[0, 2]
        v = Xs[..., 1] / z.clamp_min(1e-3) * Kt[1, 1] + Kt[1, 2]
        grid = _ndc(u, v, W, H)
        col = F.grid_sample(
            src_imgs, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )  # [S, 3, H, W]
        val = ((z > 0.2) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)).float()[
            :, None
        ]  # [S, 1, H, W]
        if ok_src is not None:
            val = (
                val
                * (
                    F.grid_sample(
                        ok_src, grid, mode="nearest", padding_mode="zeros", align_corners=True
                    )
                    > 0.5
                ).float()
            )
        c = _subset_cost(
            col, val
        )  # best-agreeing pair of sources: occluded sources do not spoil the cost
        c = F.avg_pool2d(c[None, None], win, 1, pad, count_include_pad=False)[0, 0]
        costs.append(c)
        better = c < best_cost
        best_cost = torch.where(better, c, best_cost)
        best_k = torch.where(better, torch.full_like(best_k, k), best_k)
    C = torch.stack(costs)  # [P, H, W]
    # sub-plane refinement in inverse depth (parabola through the best plane and its neighbours)
    k0 = best_k.clamp(1, n_planes - 2)
    cm, c0, cp = (
        C.gather(0, (k0 - 1)[None])[0],
        C.gather(0, k0[None])[0],
        C.gather(0, (k0 + 1)[None])[0],
    )
    den = cm - 2 * c0 + cp
    off = torch.where(den.abs() > 1e-6, 0.5 * (cm - cp) / den, torch.zeros_like(den)).clamp(
        -0.5, 0.5
    )
    step = inv_d[1] - inv_d[0]
    invd = inv_d[k0] + off * step
    invd = torch.where((best_k == 0) | (best_k == n_planes - 1), inv_d[best_k], invd)
    depth = 1.0 / invd.clamp_min(1.0 / (d_max * 1.5))
    img = blend_at_depth(depth, target_cam, src_cams, src_imgs, K, src_masks, sharp, mode)
    return (img, depth) if return_depth else img


@torch.no_grad()
def blend_at_depth(
    depth: torch.Tensor,
    target_cam,
    src_cams,
    src_imgs,
    K,
    src_masks=None,
    sharp: float = 0.04,
    mode: str = "robust",
    interp: str | None = None,
):
    """interp: "bicubic" (default), "bilinear" or "mix".  Bicubic keeps 95-97 % of the image gradient energy at a sub-pixel shift (bilinear 61-70 %; render sharpness vs the real frame 0.83 vs 0.63), at a cost of 0.2-0.3 dB
    (cross-session 17.28 vs 17.61 dB; same-pass ground-truth poses 21.17 vs 21.35): a sharper image that is a pixel or two out of place costs more squared error.  "mix" is in between (0.73, 17.45 dB).
    colour of every target pixel from the sources, given its depth [H, W] (metres): each source is sampled where the 3-D point projects.
    mode "robust": start from the source pair that agrees best and re-weight all sources by their agreement (an AVERAGE: blurs when sources are a few pixels mis-registered);
    mode "nearest": the colour of ONE source per pixel, the camera nearest to the target among the sources that see the point and agree with the best pair (keeps the texture sharp).
    """
    dev = src_imgs.device
    S, _, H, W = src_imgs.shape
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    vs, us = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    rays = torch.stack(
        [(us - Kt[0, 2]) / Kt[0, 0], (vs - Kt[1, 2]) / Kt[1, 1], torch.ones_like(us)], -1
    )
    rel = torch.linalg.inv(
        torch.tensor(np.stack(src_cams), dtype=torch.float32, device=dev)
    ) @ torch.tensor(target_cam, dtype=torch.float32, device=dev)
    R, t = rel[:, :3, :3], rel[:, :3, 3]
    P = rays * depth[..., None]
    Xs = torch.einsum("sij,hwj->shwi", R, P) + t[:, None, None, :]
    z = Xs[..., 2]
    u = Xs[..., 0] / z.clamp_min(1e-3) * Kt[0, 0] + Kt[0, 2]
    v = Xs[..., 1] / z.clamp_min(1e-3) * Kt[1, 1] + Kt[1, 2]
    grid = _ndc(u, v, W, H)
    interp = interp or DEFAULT_INTERP
    if interp == "mix":  # half bilinear, half bicubic: intermediate sharpness
        col = 0.5 * (
            F.grid_sample(src_imgs, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            + F.grid_sample(
                src_imgs, grid, mode="bicubic", padding_mode="zeros", align_corners=True
            )
        )
    else:
        col = F.grid_sample(src_imgs, grid, mode=interp, padding_mode="zeros", align_corners=True)
    val = ((z > 0.2) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)).float()[:, None]
    if src_masks is not None:
        val = (
            val
            * (
                F.grid_sample(
                    (~src_masks).float()[:, None],
                    grid,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=True,
                )
                > 0.5
            ).float()
        )
    nv = val.sum(0)
    # initial consensus = the mean of the best-agreeing pair (falls back to the mean of all visible sources)
    med = (col * val).sum(0) / nv.clamp_min(1.0)
    best = torch.full((H, W), 1e9, device=dev)
    for a in range(S):
        for b in range(a + 1, S):
            ok = (val[a, 0] > 0) & (val[b, 0] > 0)
            d = (col[a] - col[b]).abs().mean(0)
            take = ok & (d < best)
            best = torch.where(take, d, best)
            med = torch.where(take[None], 0.5 * (col[a] + col[b]), med)
    if mode == "nearest":
        dist = torch.linalg.norm(rel[:, :3, 3], dim=1)  # camera distance source <-> target
        agree = (
            val[:, 0] * ((col - med[None]).abs().mean(1) < 2 * sharp).float()
        )  # [S, H, W]: sees the point and agrees with the best pair
        score = torch.where(
            agree > 0, dist[:, None, None].expand_as(agree), torch.full_like(agree, 1e9)
        )
        pick = score.argmin(0)  # [H, W]
        chosen = col.gather(0, pick[None, None].expand(1, 3, H, W))[0]
        return torch.where((score.min(0).values < 1e9)[None], chosen, med).clamp(0, 1)
    for _ in range(2):
        w = val * torch.exp(-(col - med[None]).abs().mean(1, keepdim=True) / sharp)
        med = torch.where(nv > 0, (col * w).sum(0) / w.sum(0).clamp_min(1e-6), med)
    return med.clamp(0, 1)


@torch.no_grad()
def splat_depth(
    refs: list,
    target_cam: np.ndarray,
    K: np.ndarray,
    size: tuple,
    far: float = 200.0,
    fill_iters: int = 4,
    return_cover: bool = False,
):
    """Depth of the TARGET view by forward-warping the depth maps of reference views (depth image based rendering).
    refs: list of (cam [4, 4] world <- camera, depth [H, W] float, valid [H, W] bool).  Every valid reference pixel is back-projected, moved into the target camera and written to the nearest target
    pixel; where several land on one pixel the NEAREST surface wins (z-buffer).  Small cracks (the surface is magnified in the target) and disocclusions are filled with the FARTHEST valid
    neighbouring depth (a disoccluded area shows the background), up to `fill_iters` pixels wide; whatever stays empty is `far` (sky-like).  -> [H, W] metres.
    """
    H, W = size
    dev = "cuda"
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    vs, us = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    rays = torch.stack(
        [(us - Kt[0, 2]) / Kt[0, 0], (vs - Kt[1, 2]) / Kt[1, 1], torch.ones_like(us)], -1
    )
    Tinv = torch.linalg.inv(torch.tensor(target_cam, dtype=torch.float32, device=dev))
    buf = torch.full((H * W,), float("inf"), device=dev)
    for cam, depth, valid in refs:
        Ts = torch.tensor(cam, dtype=torch.float32, device=dev)
        P = rays * torch.as_tensor(depth, dtype=torch.float32, device=dev)[..., None]
        Xw = P @ Ts[:3, :3].T + Ts[:3, 3]
        Xt = Xw @ Tinv[:3, :3].T + Tinv[:3, 3]
        z = Xt[..., 2]
        u = Xt[..., 0] / z.clamp_min(1e-3) * Kt[0, 0] + Kt[0, 2]
        v = Xt[..., 1] / z.clamp_min(1e-3) * Kt[1, 1] + Kt[1, 2]
        ui, vi = u.round().long(), v.round().long()
        ok = (
            torch.as_tensor(valid, device=dev)
            & (z > 0.5)
            & (ui >= 0)
            & (ui < W)
            & (vi >= 0)
            & (vi < H)
        )
        buf.scatter_reduce_(0, (vi * W + ui)[ok], z[ok], reduce="amin", include_self=True)
    D = buf.view(H, W)
    cover = torch.isfinite(
        D
    )  # pixels that received a real surface (before crack / disocclusion filling)
    for _ in range(fill_iters):
        empty = torch.isinf(D)
        if not bool(empty.any()):
            break
        nb = F.max_pool2d(torch.where(empty, torch.full_like(D, -1.0), D)[None, None], 3, 1, 1)[
            0, 0
        ]
        D = torch.where(empty & (nb > 0), nb, D)
    out = torch.where(torch.isinf(D), torch.full_like(D, far), D)
    return (out, cover) if return_cover else out
