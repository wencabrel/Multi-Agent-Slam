"""Design: docs/design/map_optimizer.md

Multi-source rendering for a target that is NOT on the sources' path (cross-session), own algorithm.

Measured defects of the two-source version (NTU loop2 target, loop1 sources, 2026-12-03, looked at the pictures): road smeared (flow depth is poor on the textureless road near the direction of travel),
black holes (two photographs do not cover the target's field of view), ghosting in foliage (the sources disagree on depth).  This module:
  * ground plane per source photograph (RANSAC on the triangulated points of the lower image band), used to fill / regularise the depth of the road;
  * several sources chosen around the target (behind it: they see the road ahead of the bonnet; ahead of it; spread >= `min_spacing` m apart);
  * the depth of every source is forward-warped into the target (z-buffer), then every source is sampled at that depth and blended (core/rendering/ibr.py).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from core.rendering.ibr import _subset_cost, blend_at_depth, splat_depth


def ground_plane(
    depth: np.ndarray,
    valid: np.ndarray,
    K: np.ndarray,
    keep: np.ndarray,
    row_lo: int = 290,
    row_hi: int = 420,
    thresh: float = 0.06,
    iters: int = 300,
    seed: int = 0,
):
    """Plane n.X = h (camera frame, y down, unit n, h > 0 = camera height) of the road from the valid depth of the lower image band; -> (n, h, n_inliers) or None."""
    H, W = depth.shape
    vs, us = np.mgrid[row_lo:row_hi, 0:W]
    m = valid[row_lo:row_hi] & keep[row_lo:row_hi] & (depth[row_lo:row_hi] < 40)
    z = depth[row_lo:row_hi][m]
    X = np.stack([(us[m] - K[0, 2]) / K[0, 0] * z, (vs[m] - K[1, 2]) / K[1, 1] * z, z], 1)
    if len(X) < 300:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        s = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n[1] < 0:
            n = -n
        if n[1] < 0.8:  # a road is roughly perpendicular to the camera's down axis
            continue
        d = n @ s[0]
        k = int((np.abs(X @ n - d) < thresh).sum())
        if k > best_n:
            best, best_n = (n, d), k
    if best is None or best_n < 200:
        return None
    n, d = best
    inl = np.abs(X @ n - d) < thresh
    c = X[inl].mean(0)
    n = np.linalg.svd(X[inl] - c, full_matrices=False)[2][-1]
    if n[1] < 0:
        n = -n
    return n, float(n @ c), int(inl.sum())


def merge_depths(ds: list, vs: list, baselines: list, rel_tol: float = 0.12):
    """Depth of one photograph from SEVERAL partner views.  A foliage pixel hidden from the frame ahead is usually visible from the frame behind (the occlusions fall on opposite sides): measured on NTU loop1, 26 %
    of the foliage pixels had no valid depth from a single partner (forward-backward check), and the render then had no surface there.  Where several partners are valid and agree (within rel_tol) the depth is
    the baseline-weighted mean; where they disagree the longer baseline (more accurate triangulation) wins; where one is valid it is used.  -> (depth, valid).
    """
    D = np.stack(ds)
    V = np.stack(vs)
    w = np.asarray(baselines, np.float32)[:, None, None] * V
    wsum = w.sum(0)
    mean = (D * w).sum(0) / np.maximum(wsum, 1e-6)
    spread = (np.where(V, np.abs(D - mean[None]), 0) / np.maximum(mean[None], 1e-3)).max(0)
    longest = np.take_along_axis(D, np.argmax(w, 0)[None], 0)[0]
    out = np.where(spread < rel_tol, mean, longest)
    valid = V.any(0)
    return np.where(valid, out, np.stack(ds)[0]).astype(np.float32), valid


def session_plane(planes: list, h_range=(0.8, 2.6), max_tilt_deg: float = 15.0):
    """One road plane (n, h) in the CAMERA frame for a whole session, from per-frame fits [(n, h, n_inliers)].  Measured (NTU loop1, 2026-12-03): per-frame RANSAC fits on flow depth were implausible in 44 % of the
    frames (height -2.3 .. +2.8 m, tilt off by up to 24 deg) and still scattered +-0.3 m / +-3 deg among the plausible ones.  The camera is rigid on the car, so the plane is nearly constant: the median of the plausible
    fits is a much better plane than any single noisy fit.  -> (unit n, h, number of fits used) or None.
    """
    good = [
        (np.asarray(n, float), float(h))
        for n, h, _ in planes
        if h_range[0] < h < h_range[1]
        and np.degrees(np.arccos(np.clip(abs(n[1]), 0, 1))) < max_tilt_deg
    ]
    if len(good) < 5:
        return None
    n = np.median(np.stack([g[0] for g in good]), 0)
    return n / np.linalg.norm(n), float(np.median([g[1] for g in good])), len(good)


def regularise_depth(
    depth: np.ndarray,
    valid: np.ndarray,
    plane,
    K: np.ndarray,
    keep: np.ndarray,
    tol: float = 0.25,
    max_z: float = 50.0,
    min_z: float = 3.0,
):
    """Below the horizon of the plane, a pixel with no valid depth, or a depth within `tol` (relative) of the plane's, takes the plane's depth (a road is not a free-form surface); other depths (cars,
    kerbs, vegetation standing on the road) are kept.  min_z: no plane fill closer than this.  Within 1-3 m of the camera a sideways shift of the target magnifies the splat so much that it leaves rows of
    cracks (a dashed / checkerboard pattern on the road in front of the bonnet, NTU 2026-12-03); those pixels are better left without depth (smooth fill).  -> (depth, valid).
    """
    if plane is None:
        return depth, valid
    n, h, _ = plane
    H, W = depth.shape
    vs, us = np.mgrid[0:H, 0:W]
    ndr = n[0] * (us - K[0, 2]) / K[0, 0] + n[1] * (vs - K[1, 2]) / K[1, 1] + n[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        zp = h / ndr
    ok = (ndr > 0.04) & (zp < max_z) & (zp > min_z) & (vs > 250)
    near = valid & (np.abs(depth - zp) < tol * zp)
    take = ok & (near | ~valid) & keep
    d = np.where(take, zp, depth).astype(np.float32)
    return d, valid | take


def choose_sources(
    cams: list,
    target_cam: np.ndarray,
    max_dist: float = 4.0,
    max_head_deg: float = 25.0,
    n_src: int = 5,
    min_spacing: float = 0.9,
    behind: tuple | None = None,
):
    """indices of up to n_src source cameras near the target (heading within max_head_deg), nearest first, each at least min_spacing m from the ones already chosen.
    behind=(lo, hi): one of the sources is the nearest camera that is lo..hi metres BEHIND the target along its forward axis: it sees the road just ahead of the target's bonnet, which sources ahead of the
    target cannot (measured: black band at the bottom of the render without it)."""
    c = np.array([x[:3, 3] for x in cams])
    f = np.array([x[:3, 2] for x in cams])
    d = np.linalg.norm(c - target_cam[:3, 3], axis=1)
    ok = np.nonzero((d < max_dist) & (f @ target_cam[:3, 2] > np.cos(np.radians(max_head_deg))))[0]
    out = []
    if behind is not None:
        along = (c - target_cam[:3, 3]) @ target_cam[:3, 2]
        lat = np.linalg.norm(
            (c - target_cam[:3, 3]) - along[:, None] * target_cam[:3, 2][None], axis=1
        )
        cand = [i for i in ok if -behind[1] <= along[i] <= -behind[0] and lat[i] < max_dist]
        if cand:
            out.append(int(min(cand, key=lambda i: lat[i])))
    for i in ok[np.argsort(d[ok])]:
        if all(np.linalg.norm(c[i] - c[j]) >= min_spacing for j in out):
            out.append(int(i))
        if len(out) == n_src:
            break
    return out


def render_multi(
    target_cam,
    srcs: list,
    K,
    size,
    hood_t,
    mode: str = "robust",
    sharp: float = 0.04,
    ground_fill: bool = False,
    refine: bool = False,
    oracle_rgb=None,
    fill_mask: np.ndarray | None = None,
    match_exposure: bool = False,
    return_warps: bool = False,
    **refine_kw,
):
    """srcs: list of (cam, bgr_image uint8 [H, W, 3], depth [H, W], valid [H, W]).  -> (image [H, W, 3] float BGR in [0, 1], coverage [H, W] bool = some source sees the point)"""
    refs = [(q[0], q[2], q[3]) for q in srcs]
    D = splat_depth(refs, target_cam, K, size)
    imgs = torch.stack(
        [
            torch.from_numpy(np.ascontiguousarray(q[1][..., ::-1])).permute(2, 0, 1).float().cuda()
            / 255.0
            for q in srcs
        ]
    )
    cams = [q[0] for q in srcs]
    if refine:
        D = refine_depth(
            D,
            target_cam,
            cams,
            imgs,
            K,
            hood_t[None].expand(len(srcs), -1, -1),
            oracle_rgb=oracle_rgb,
            **refine_kw,
        )
    masks = hood_t[None].expand(len(srcs), -1, -1)
    if mode == "layered":
        img = render_layered(target_cam, srcs, K, size, hood_t, ground_fill=ground_fill)
        if fill_mask is not None:
            img = fill_holes(img, fill_mask)
        if return_warps:
            col, val = warp_sources(D, target_cam, cams, imgs, K, masks)
            return img, D.cpu().numpy(), col.cpu().numpy(), val.cpu().numpy()
        return img, D.cpu().numpy()
    if match_exposure:
        imgs = imgs * exposure_gains(D, target_cam, cams, imgs, K, masks)[:, :, None, None]
    if (
        mode == "mix"
    ):  # mean of the sharp (nearest-source) and the averaged (robust) rendering: lower squared error where the geometry is uncertain (foliage)
        out = 0.5 * (
            blend_at_depth(
                D, target_cam, cams, imgs, K, src_masks=masks, sharp=sharp, mode="nearest"
            )
            + blend_at_depth(
                D, target_cam, cams, imgs, K, src_masks=masks, sharp=sharp, mode="robust"
            )
        )
    else:
        out = blend_at_depth(D, target_cam, cams, imgs, K, src_masks=masks, sharp=sharp, mode=mode)
    img = np.ascontiguousarray(out.permute(1, 2, 0).cpu().numpy()[..., ::-1])
    if fill_mask is not None:
        img = fill_holes(img, fill_mask)
    if return_warps:
        col, val = warp_sources(D, target_cam, cams, imgs, K, masks)
        return img, D.cpu().numpy(), col.cpu().numpy(), val.cpu().numpy()
    return img, D.cpu().numpy()


@torch.no_grad()
def refine_depth(
    depth: torch.Tensor,
    target_cam,
    src_cams,
    src_imgs: torch.Tensor,
    K,
    src_masks=None,
    rel_range: float = 0.3,
    n_cand: int = 21,
    win: int = 5,
    prior: float = 0.02,
    oracle_rgb: torch.Tensor | None = None,
):
    """Cross-source depth refinement (sources only, the target photograph is never used).  The forward-warped depth is a good prior but wrong where the flow depth of a source was wrong.  For every target
    pixel, depths d0 * (1 + delta), delta in [-rel_range, rel_range], are tried; the cost of a candidate is the colour disagreement between the best-agreeing PAIR of sources that see the point (so a source looking
    at an occluder does not spoil it), box-filtered over `win` pixels, plus `prior` * |delta| (stay with the prior unless the sources clearly prefer another depth).  -> refined depth [H, W].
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
    ok_src = None if src_masks is None else (~src_masks).float()[:, None]
    deltas = torch.linspace(-rel_range, rel_range, n_cand, device=dev)
    best = torch.full((H, W), 1e9, device=dev)
    best_d = depth.clone()
    for dl in deltas:
        d = depth * (1.0 + dl)
        Xs = torch.einsum("sij,hwj->shwi", R, rays * d[..., None]) + t[:, None, None, :]
        z = Xs[..., 2]
        u = Xs[..., 0] / z.clamp_min(1e-3) * Kt[0, 0] + Kt[0, 2]
        v = Xs[..., 1] / z.clamp_min(1e-3) * Kt[1, 1] + Kt[1, 2]
        grid = torch.stack([2.0 * u / (W - 1) - 1.0, 2.0 * v / (H - 1) - 1.0], -1)
        col = F.grid_sample(
            src_imgs, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        val = ((z > 0.2) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)).float()[:, None]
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
        if (
            oracle_rgb is not None
        ):  # DIAGNOSTIC ONLY (uses the real target frame): the best-matching visible source per pixel
            dd = (col - oracle_rgb[None]).abs().mean(1)
            c = torch.where(val[:, 0] > 0, dd, torch.full_like(dd, 1.0)).min(0).values
        else:
            c = _subset_cost(col, val)
        c = (
            F.avg_pool2d(c[None, None], win, 1, win // 2, count_include_pad=False)[0, 0]
            + prior * dl.abs()
        )
        better = c < best
        best = torch.where(better, c, best)
        best_d = torch.where(better, d, best_d)
    return best_d


def fill_holes(img_bgr: np.ndarray, region: np.ndarray, radius: int = 7) -> np.ndarray:
    """Inpaint (Telea) the pixels of `region` (bool) that no source photograph sees (exactly black in the rendering).  This is NOT recovered content: it extends the surrounding colours so that the image has no
    black holes (a black pixel costs ~10x the squared error of a plausible colour)."""
    import cv2

    hole = (img_bgr.sum(2) == 0) & region
    if not hole.any():
        return img_bgr
    u8 = (np.clip(img_bgr, 0, 1) * 255).astype(np.uint8)
    out = (
        cv2.inpaint(u8, hole.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA).astype(np.float32)
        / 255
    )
    return np.where(hole[..., None], out, img_bgr)


@torch.no_grad()
def exposure_gains(
    depth: torch.Tensor,
    target_cam,
    src_cams,
    src_imgs: torch.Tensor,
    K,
    src_masks=None,
    lo: float = 0.7,
    hi: float = 1.4,
) -> torch.Tensor:
    """Per-source, per-channel gain [S, 3] that makes the sources agree in brightness where they overlap in the target view (auto-exposure and lighting differ between photographs; without it the
    switch from one source to another leaves visible rectangular tone patches).  gain_s = median over the pixels seen by >= 2 sources of (mean colour of the OTHER sources) / (colour of s), clipped.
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
    Xs = (
        torch.einsum("sij,hwj->shwi", rel[:, :3, :3], rays * depth[..., None])
        + rel[:, :3, 3][:, None, None, :]
    )
    z = Xs[..., 2]
    u = Xs[..., 0] / z.clamp_min(1e-3) * Kt[0, 0] + Kt[0, 2]
    v = Xs[..., 1] / z.clamp_min(1e-3) * Kt[1, 1] + Kt[1, 2]
    grid = torch.stack([2.0 * u / (W - 1) - 1.0, 2.0 * v / (H - 1) - 1.0], -1)
    col = F.grid_sample(src_imgs, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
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
    gains = torch.ones(S, 3, device=dev)
    for sidx in range(S):
        others = val.sum(0) - val[sidx]
        m = (val[sidx, 0] > 0) & (others[0] > 0) & (col[sidx].mean(0) > 0.05)
        if int(m.sum()) < 500:
            continue
        mean_o = ((col * val).sum(0) - col[sidx] * val[sidx]) / others.clamp_min(1.0)
        for c in range(3):
            gains[sidx, c] = (mean_o[c][m] / col[sidx, c][m].clamp_min(1e-3)).median()
    return gains.clamp(lo, hi)


@torch.no_grad()
def warp_sources(
    depth: torch.Tensor, target_cam, src_cams, src_imgs: torch.Tensor, K, src_masks=None
):
    """Every source photograph sampled into the target view at `depth` -> (colours [S, 3, H, W] RGB in [0, 1], visibility [S, H, W] in {0, 1}).  Input of the learned refinement (core/rendering/refine_net.py)."""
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
    Xs = (
        torch.einsum("sij,hwj->shwi", rel[:, :3, :3], rays * depth[..., None])
        + rel[:, :3, 3][:, None, None, :]
    )
    z = Xs[..., 2]
    u = Xs[..., 0] / z.clamp_min(1e-3) * Kt[0, 0] + Kt[0, 2]
    v = Xs[..., 1] / z.clamp_min(1e-3) * Kt[1, 1] + Kt[1, 2]
    grid = torch.stack([2.0 * u / (W - 1) - 1.0, 2.0 * v / (H - 1) - 1.0], -1)
    col = F.grid_sample(src_imgs, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    val = ((z > 0.2) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)).float()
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
                )[:, 0]
                > 0.5
            ).float()
        )
    return col, val


@torch.no_grad()
def render_layered(
    target_cam, srcs: list, K, size, hood_t, grow: int = 2, ground_fill: bool = False
) -> np.ndarray:
    """Per-source rendering with fall-back, instead of one merged depth.  Measured (NTU loop2 cross-session, 2026-12-03): 1 source 17.55 dB, 2 sources 17.21, 3 sources 16.63 with the merged z-buffer + colour-consensus
    blend: a wrong depth from ANY source contaminates every pixel (flying pixels in foliage win the z-buffer), and the colour gate then picks colours by agreement with that wrong depth (ghosts, doubled edges).
    Here each source is forward-warped with ITS OWN depth only (self-consistent with its own colours), sources are visited from the nearest camera outward, and a farther source is used only where all nearer
    ones have no surface (hole, disocclusion, outside their image).  `grow` px dilation of the covered area includes the cracks that the splat fills.  -> BGR float image [H, W, 3], zeros where no source covers.
    """
    H, W = size
    order = sorted(
        range(len(srcs)), key=lambda q: np.linalg.norm(srcs[q][0][:3, 3] - target_cam[:3, 3])
    )
    out = torch.zeros(3, H, W, device="cuda")
    done = torch.zeros(H, W, dtype=torch.bool, device="cuda")
    for rank, q in enumerate(order):
        cam, im, depth, valid = srcs[q][:4]
        D, cover = splat_depth([(cam, depth, valid)], target_cam, K, size, return_cover=True)
        if ground_fill and len(srcs[q]) > 4 and srcs[q][4] is not None:
            D = ground_fill_depth(D, srcs[q][4], cam, target_cam, K)
        cover = F.max_pool2d(cover[None, None].float(), 2 * grow + 1, 1, grow)[0, 0] > 0
        t = (
            torch.from_numpy(np.ascontiguousarray(im[..., ::-1]))
            .permute(2, 0, 1)
            .float()
            .cuda()[None]
            / 255.0
        )
        col = blend_at_depth(D, target_cam, [cam], t, K, src_masks=hood_t[None], mode="robust")
        if rank == 0:
            out = (
                col.clone()
            )  # the nearest source everywhere, disocclusions stretched with its own background (scores better than inpainting them)
            done = cover & (col.sum(0) > 0)
            continue
        take = cover & ~done & (col.sum(0) > 0)
        out = torch.where(take[None], col, out)
        done |= take
    return np.ascontiguousarray(out.permute(1, 2, 0).cpu().numpy()[..., ::-1])


@torch.no_grad()
def ground_fill_depth(
    D: torch.Tensor,
    plane_src,
    src_cam: np.ndarray,
    target_cam: np.ndarray,
    K,
    far: float = 200.0,
    z_min: float = 1.5,
    z_max: float = 60.0,
) -> torch.Tensor:
    """Pixels that no source surface reached are set to `far` by the splat.  In the lettering on the road (NTU frame 152, 2026-12-03) 91 % of the pixels had no surface: the road was rendered as if at infinity, no
    parallax, so the letters landed 9-22 px off and looked garbled.  A road pixel without depth lies on the ground plane: its depth is where its ray meets the road plane of the source, moved into the target
    camera by the relative pose (X_s = R X_t + t, n_s.X_s = h_s  =>  n_t = R^T n_s, h_t = h_s - n_s.t).  Only pixels BELOW the plane's horizon in the target are filled; the sky and everything above stays far.
    """
    n_s, h_s = np.asarray(plane_src[0], np.float64), float(plane_src[1])
    rel = np.linalg.inv(src_cam) @ target_cam
    R, t = rel[:3, :3], rel[:3, 3]
    n_t = R.T @ n_s
    h_t = h_s - float(n_s @ t)
    H, W = D.shape
    dev = D.device
    vs, us = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    nt = torch.tensor(n_t, dtype=torch.float32, device=dev)
    ndr = (
        nt[0] * (us - float(K[0, 2])) / float(K[0, 0])
        + nt[1] * (vs - float(K[1, 2])) / float(K[1, 1])
        + nt[2]
    )
    zp = h_t / ndr.clamp_min(1e-6)
    fill = (D >= 0.9 * far) & (ndr > 0.04) & (zp > z_min) & (zp < z_max)
    return torch.where(fill, zp.to(D.dtype), D)
