"""Design: docs/design/map_optimizer.md

Phase 3, stage 1: a standard 3D Gaussian Splatting model initialised from a (coloured) radar map: the 3DGS baseline the Super4DR growth / separation / regularisation modules are measured against.

Parameters per Gaussian: centre, SH DC colour (the paper's SH in R^3), opacity, anisotropic scale, rotation.  Initialisation as in the paper (Sec. IV-A): centres = radar map points, SH from RGB pixels,
scale from the distance to neighbours, opacity 0.1, identity rotation.  Optimisation: Adam, 3DGS learning rates, L1 + SSIM, densification (clone / split / prune) every 100 steps from iteration 500 with
gradient threshold 5e-4 (paper, Sec. V-B), opacity reset every 3000 steps.

Rasterizer: graphdeco-inria diff-gaussian-rasterization (built in the project environment, see memory phase3-setup-findings).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

C0 = 0.28209479177387814


def inv_sigmoid(x):
    return torch.log(x / (1 - x))


def build_rotation(q):
    q = F.normalize(q, dim=1)
    r, x, y, z = q.unbind(1)
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - r * z),
            2 * (x * z + r * y),
            2 * (x * y + r * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - r * x),
            2 * (x * z - r * y),
            2 * (y * z + r * x),
            1 - 2 * (x * x + y * y),
        ],
        1,
    )
    return R.reshape(-1, 3, 3)


def _gauss_window(size=11, sigma=1.5, ch=3, device="cuda"):
    g = torch.tensor(
        [math.exp(-((x - size // 2) ** 2) / (2 * sigma**2)) for x in range(size)], device=device
    )
    g = (g / g.sum())[:, None]
    w = (g @ g.T)[None, None]
    return w.expand(ch, 1, size, size).contiguous()


def ssim(a, b, size=11):
    """a, b [3, H, W] in [0, 1]."""
    a, b = a[None], b[None]
    w = _gauss_window(size, 1.5, a.shape[1], a.device)
    mu1, mu2 = F.conv2d(a, w, padding=size // 2, groups=a.shape[1]), F.conv2d(
        b, w, padding=size // 2, groups=a.shape[1]
    )
    s11 = F.conv2d(a * a, w, padding=size // 2, groups=a.shape[1]) - mu1**2
    s22 = F.conv2d(b * b, w, padding=size // 2, groups=a.shape[1]) - mu2**2
    s12 = F.conv2d(a * b, w, padding=size // 2, groups=a.shape[1]) - mu1 * mu2
    c1, c2 = 0.01**2, 0.03**2
    return (
        ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1**2 + mu2**2 + c1) * (s11 + s22 + c2))
    ).mean()


class GaussianModel:
    def __init__(
        self,
        xyz: np.ndarray,
        rgb: np.ndarray,
        extent: float,
        device="cuda",
        init_opacity: np.ndarray | None = None,
    ):
        """init_opacity: [N] float in (0, 1), per-Gaussian initial opacity (from a physical prior, e.g. radar power).  If None, all 0.1 (3DGS default)."""
        from simple_knn._C import distCUDA2

        self.device, self.extent = device, extent
        p = torch.tensor(xyz, dtype=torch.float32, device=device)
        d2 = torch.clamp_min(distCUDA2(p), 1e-7)
        self.xyz = p.requires_grad_(True)
        self.f_dc = (
            (torch.tensor(rgb, dtype=torch.float32, device=device) - 0.5) / C0
        ).requires_grad_(True)
        self.scaling = torch.log(torch.sqrt(d2))[:, None].repeat(1, 3).requires_grad_(True)
        rot = torch.zeros(len(p), 4, device=device)
        rot[:, 0] = 1
        self.rotation = rot.requires_grad_(True)
        if init_opacity is None:
            o = 0.1 * torch.ones(len(p), 1, device=device)
        else:
            o = torch.tensor(init_opacity.astype(np.float32), device=device).clamp(0.01, 0.99)[
                :, None
            ]
        self.opacity = inv_sigmoid(o).requires_grad_(True)
        # paper's resplit hyperparameters (Super4DR Sec. IV-B2): M offsets per seed, scale decayed by alpha; percent_dense_cap bounds the spatial sigma so a Gaussian in a sparse region does not spray very far.
        self.resplit_M = 2
        self.resplit_alpha = 0.6
        self.percent_dense_cap = 0.02
        self._setup_optimizer()

    # ---- optimisation state ----------------------------------------------------------------
    def _setup_optimizer(self):
        e = self.extent
        groups = [
            {"params": [self.xyz], "lr": 1.6e-4 * e, "name": "xyz"},
            {"params": [self.f_dc], "lr": 2.5e-3, "name": "f_dc"},
            {"params": [self.opacity], "lr": 0.05, "name": "opacity"},
            {"params": [self.scaling], "lr": 5e-3, "name": "scaling"},
            {"params": [self.rotation], "lr": 1e-3, "name": "rotation"},
        ]
        self.opt = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
        self.xyz_lr0, self.xyz_lr1 = 1.6e-4 * e, 1.6e-6 * e
        self.grad_accum = torch.zeros(len(self.xyz), 1, device=self.device)
        self.denom = torch.zeros(len(self.xyz), 1, device=self.device)
        self.max_radii = torch.zeros(len(self.xyz), device=self.device)

    def update_lr(self, it, total):
        t = min(it / total, 1.0)
        lr = (
            0.0
            if self.xyz_lr0 == 0.0
            else math.exp(math.log(self.xyz_lr0) * (1 - t) + math.log(self.xyz_lr1) * t)
        )
        for g in self.opt.param_groups:
            if g["name"] == "xyz":
                g["lr"] = lr

    def _replace(self, name, new):
        for g in self.opt.param_groups:
            if g["name"] == name:
                old = g["params"][0]
                st = self.opt.state.pop(old, None)
                g["params"][0] = new
                if st is not None:
                    self.opt.state[new] = st
        setattr(self, name, new)

    def _prune_opt(self, keep):
        for g in self.opt.param_groups:
            old = g["params"][0]
            st = self.opt.state.get(old)
            new = old[keep].detach().clone().requires_grad_(True)
            if st is not None:
                del self.opt.state[old]
                st["exp_avg"], st["exp_avg_sq"] = st["exp_avg"][keep], st["exp_avg_sq"][keep]
                self.opt.state[new] = st
            g["params"][0] = new
            setattr(self, g["name"], new)

    def _extend_opt(self, ext: dict):
        for g in self.opt.param_groups:
            old = g["params"][0]
            add = ext[g["name"]]
            st = self.opt.state.get(old)
            new = torch.cat([old.detach(), add], 0).requires_grad_(True)
            if st is not None:
                del self.opt.state[old]
                st["exp_avg"] = torch.cat([st["exp_avg"], torch.zeros_like(add)], 0)
                st["exp_avg_sq"] = torch.cat([st["exp_avg_sq"], torch.zeros_like(add)], 0)
                self.opt.state[new] = st
            g["params"][0] = new
            setattr(self, g["name"], new)

    # ---- densification (3DGS) --------------------------------------------------------------
    def accumulate(self, viewspace_grad, visible):
        self.grad_accum[visible] += torch.norm(viewspace_grad[visible, :2], dim=-1, keepdim=True)
        self.denom[visible] += 1

    def densify_and_prune(
        self, grad_thresh=5e-4, min_opacity=0.005, percent_dense=0.01, max_gaussians=6_000_000
    ):
        grads = self.grad_accum / self.denom.clamp_min(1)
        grads[grads.isnan()] = 0.0
        scale_max = torch.exp(self.scaling).max(1).values
        sel = grads.squeeze() >= grad_thresh
        n0 = len(self.xyz)
        if n0 < max_gaussians:
            # clone small, split large
            clone = sel & (scale_max <= percent_dense * self.extent)
            split = sel & (scale_max > percent_dense * self.extent)
            ext = {
                "xyz": self.xyz[clone].detach(),
                "f_dc": self.f_dc[clone].detach(),
                "opacity": self.opacity[clone].detach(),
                "scaling": self.scaling[clone].detach(),
                "rotation": self.rotation[clone].detach(),
            }
            if split.any():
                # Super4DR Sec. IV-B2 Eq. 26-27 (geometry-aware resplit): offsets ~ N(0, spatial_scale) using the distance to the nearest Gaussian, NOT the visual-scale that gradient-split uses.
                # The 3DGS offset ~ N(0, visual_scale) puts the new centres off the physical surface (measured: precision 0.44 -> 0.29 on cp).  Scale decayed by alpha (not 1 / 1.6).
                from scipy.spatial import cKDTree

                xyz_np = self.xyz.detach().cpu().numpy()
                sel_idx = torch.nonzero(split).squeeze(1).cpu().numpy()
                d_nn, _ = cKDTree(xyz_np).query(xyz_np[sel_idx], k=2)
                spatial = torch.tensor(d_nn[:, 1], dtype=torch.float32, device=self.device).clamp(
                    min=1e-3, max=self.percent_dense_cap * self.extent
                )
                M, alpha = self.resplit_M, self.resplit_alpha
                s_sp = spatial.repeat(M)[:, None].expand(
                    -1, 3
                )  # [M*I, 3] isotropic sigma = spatial scale
                R = build_rotation(self.rotation[split].detach()).repeat(M, 1, 1)
                off = (R @ (torch.randn_like(s_sp) * s_sp)[..., None])[..., 0]
                old_sc = torch.exp(self.scaling[split].detach()).repeat(M, 1)
                ext["xyz"] = torch.cat([ext["xyz"], self.xyz[split].detach().repeat(M, 1) + off])
                ext["f_dc"] = torch.cat([ext["f_dc"], self.f_dc[split].detach().repeat(M, 1)])
                ext["opacity"] = torch.cat(
                    [ext["opacity"], self.opacity[split].detach().repeat(M, 1)]
                )
                ext["scaling"] = torch.cat([ext["scaling"], torch.log(alpha * old_sc)])
                ext["rotation"] = torch.cat(
                    [ext["rotation"], self.rotation[split].detach().repeat(M, 1)]
                )
            n_split_remove = split
            if len(ext["xyz"]):
                self._extend_opt(ext)
            rm = torch.cat(
                [
                    n_split_remove,
                    torch.zeros(len(self.xyz) - n0, dtype=torch.bool, device=self.device),
                ]
            )
            keep = ~rm
            if (~keep).any():
                self._prune_opt(keep)
        # prune
        prune = (torch.sigmoid(self.opacity).squeeze() < min_opacity) | (
            torch.exp(self.scaling).max(1).values > 0.1 * self.extent
        )
        if prune.any():
            self._prune_opt(~prune)
        n = len(self.xyz)
        self.grad_accum = torch.zeros(n, 1, device=self.device)
        self.denom = torch.zeros(n, 1, device=self.device)
        self.max_radii = torch.zeros(n, device=self.device)

    def interpolate(self, opacity_thresh=0.3, k=4, dmax=0.6, min_gap=0.12, max_new=150_000):
        """geometry-aware densification (Super4DR Sec. IV-B2, Eq. 28-29): for each opaque Gaussian, its k nearest opaque neighbours within dmax; a new Gaussian at the mean of the neighbours, colour
        interpolated with inverse-distance weights, scale = mean neighbour distance, opacity 0.1, identity rotation.  Placement follows the local geometry, not the rendering gradient (which put the
        gradient-split Gaussians off the surface: precision 0.41 -> 0.29 in the stage-1 baseline).  New centres closer than min_gap to an existing centre are dropped (no redundant points).
        """
        from scipy.spatial import cKDTree

        op = torch.sigmoid(self.opacity).squeeze()
        idx = torch.nonzero(op > opacity_thresh).squeeze(1)
        if len(idx) < k + 1:
            return 0
        P = self.xyz[idx].detach().cpu().numpy()
        d, nb = cKDTree(P).query(P, k=k + 1)
        d, nb = d[:, 1:], nb[:, 1:]
        ok = d.max(1) <= dmax
        if ok.sum() == 0:
            return 0
        Pn = P[nb[ok]]  # [M, k, 3]
        new = Pn.mean(1)
        w = 1.0 / np.maximum(d[ok], 1e-3)
        w = w / w.sum(1, keepdims=True)
        col = (self.f_dc[idx].detach().cpu().numpy()[nb[ok]] * w[..., None]).sum(1)
        sc = d[ok].mean(1)
        gap, _ = cKDTree(self.xyz.detach().cpu().numpy()).query(new)
        keep = gap > min_gap
        new, col, sc = new[keep], col[keep], sc[keep]
        if len(new) > max_new:
            sel = np.random.default_rng(0).choice(len(new), max_new, replace=False)
            new, col, sc = new[sel], col[sel], sc[sel]
        if len(new) == 0:
            return 0
        dev = self.device
        rot = torch.zeros(len(new), 4, device=dev)
        rot[:, 0] = 1
        self._extend_opt(
            {
                "xyz": torch.tensor(new, dtype=torch.float32, device=dev),
                "f_dc": torch.tensor(col, dtype=torch.float32, device=dev),
                "opacity": inv_sigmoid(0.1 * torch.ones(len(new), 1, device=dev)),
                "scaling": torch.log(torch.tensor(sc, dtype=torch.float32, device=dev))[
                    :, None
                ].repeat(1, 3),
                "rotation": rot,
            }
        )
        n = len(self.xyz)
        self.grad_accum = torch.zeros(n, 1, device=dev)
        self.denom = torch.zeros(n, 1, device=dev)
        self.max_radii = torch.zeros(n, device=dev)
        return len(new)

    def _reset_stats(self):
        n = len(self.xyz)
        self.grad_accum = torch.zeros(n, 1, device=self.device)
        self.denom = torch.zeros(n, 1, device=self.device)
        self.max_radii = torch.zeros(n, device=self.device)

    def prune_unsupported(self, support_tree, radius):
        """radar-grounded pruning: drop Gaussians farther than `radius` from every seed point (radar map + ground completion).  Radar fixes where structure is; the images refine how it looks.
        Measured (stage-1 diagnostics on cp): Gaussians created by gradient densification are 20-22 % within 0.3 m of the LiDAR vs 52 % for the seeds, and 11.6 % of them lie above the
        LiDAR's height ceiling where the radar map has none.  -> number pruned."""
        d, _ = support_tree.query(self.xyz.detach().cpu().numpy())
        drop = torch.tensor(d > radius, device=self.device)
        if drop.any():
            self._prune_opt(~drop)
            self._reset_stats()
        return int(drop.sum())

    @torch.no_grad()
    def prune_sky_floaters(
        self, cams_data, sky_masks, min_views: int = 3, sky_hit_ratio: float = 0.7
    ):
        """Super4DR sky-floater decoupling (own compact variant).

        For each Gaussian, project its centre into each camera.  If it falls inside the sky mask of that view, count it as a "sky hit"; if it falls inside the image at all (whatever class), count it as "seen".
        A Gaussian is a sky floater when it is seen by at least `min_views` cameras AND the majority of those views (>= sky_hit_ratio of the hits) call it sky.  These Gaussians are pruned.

        cams_data: list of (world_view [4,4], K [3,3], W, H) tuples.  sky_masks: [N, H, W] bool torch tensor on the device.
        -> number of Gaussians pruned.
        """
        xyz = self.xyz.detach()
        seen = torch.zeros(len(xyz), dtype=torch.int32, device=self.device)
        in_sky = torch.zeros(len(xyz), dtype=torch.int32, device=self.device)
        for (wv, K, W, H), msk in zip(cams_data, sky_masks):
            # world_view in the rasterizer convention is w2c^T (we store it that way); recover w2c then project
            w2c = wv.T  # [4,4]
            Xc = xyz @ w2c[:3, :3].T + w2c[:3, 3]  # [N, 3] in the camera frame
            z = Xc[:, 2]
            u = Xc[:, 0] / z.clamp_min(1e-3) * float(K[0, 0]) + float(K[0, 2])
            v = Xc[:, 1] / z.clamp_min(1e-3) * float(K[1, 1]) + float(K[1, 2])
            in_frame = (z > 1.0) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
            seen += in_frame.int()
            if in_frame.any():
                ui = u[in_frame].long().clamp(0, W - 1)
                vi = v[in_frame].long().clamp(0, H - 1)
                sky_hit = msk[vi, ui]
                idx = torch.nonzero(in_frame).squeeze(1)
                in_sky[idx] += sky_hit.int()
        drop = (seen >= min_views) & (in_sky >= (sky_hit_ratio * seen.float()).round().int())
        if drop.any():
            self._prune_opt(~drop)
            self._reset_stats()
        return int(drop.sum())

    @torch.no_grad()
    def limit_anisotropy(self, max_ratio: float) -> None:
        """Hard limit: the longest axis of every Gaussian is at most max_ratio times its shortest axis (the short axes are raised; the longest is untouched).  Needle-like Gaussians stretched along a
        viewing ray fit one view and smear in every other: streaks and radial fans in the renders of novel views.
        """
        floor = self.scaling.max(1, keepdim=True).values - float(np.log(max_ratio))
        self.scaling.copy_(torch.maximum(self.scaling, floor))

    def prune_isolated(self, k=8, tau_d=0.6, tau_s=0.4):
        """the paper's neighbourhood-based pruning (Sec. IV-C2): drop a Gaussian when its mean distance to its k nearest neighbours exceeds tau_d AND its scale exceeds tau_s."""
        from scipy.spatial import cKDTree

        P = self.xyz.detach().cpu().numpy()
        d, _ = cKDTree(P).query(P, k=k + 1)
        far = torch.tensor(d[:, 1:].mean(1) > tau_d, device=self.device)
        big = torch.exp(self.scaling).max(1).values > tau_s
        drop = far & big
        if drop.any():
            self._prune_opt(~drop)
            self._reset_stats()
        return int(drop.sum())

    def reset_opacity(self):
        new = (
            inv_sigmoid(torch.clamp_max(torch.sigmoid(self.opacity), 0.01))
            .detach()
            .clone()
            .requires_grad_(True)
        )
        self._replace("opacity", new)
        for g in self.opt.param_groups:
            if g["name"] == "opacity":
                st = self.opt.state.get(g["params"][0])
                if st is not None:
                    st["exp_avg"].zero_()
                    st["exp_avg_sq"].zero_()

    # ---- rendering -------------------------------------------------------------------------
    def render(self, cam, bg=None):
        """cam: dict(world_view [4,4], full_proj [4,4], center [3], tanx, tany, W, H) as torch tensors on the device."""
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

        bg = torch.zeros(3, device=self.device) if bg is None else bg
        sett = GaussianRasterizationSettings(
            image_height=cam["H"],
            image_width=cam["W"],
            tanfovx=cam["tanx"],
            tanfovy=cam["tany"],
            bg=bg,
            scale_modifier=1.0,
            viewmatrix=cam["world_view"],
            projmatrix=cam["full_proj"],
            sh_degree=0,
            campos=cam["center"],
            prefiltered=False,
            debug=False,
        )
        screen = torch.zeros_like(self.xyz, requires_grad=True) + 0
        try:
            screen.retain_grad()
        except Exception:
            pass
        img, radii = GaussianRasterizer(sett)(
            means3D=self.xyz,
            means2D=screen,
            shs=self.f_dc[:, None, :],
            colors_precomp=None,
            opacities=torch.sigmoid(self.opacity),
            scales=torch.exp(self.scaling),
            rotations=F.normalize(self.rotation),
            cov3D_precomp=None,
        )
        return img, radii, screen

    def render_depth(self, cam):
        """Differentiable depth render in ONE rasterizer pass: the camera-space z of each Gaussian goes in colour channel 0, a constant 1 in channel 1 (the accumulated opacity), so
        depth = channel0 / channel1 is the alpha-weighted depth of the surface at the pixel.  -> (depth [1, H, W], alpha [1, H, W]).  Gradients flow to the Gaussian centres, opacities and scales.
        """
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

        w2c = cam["world_view"].T  # rasterizer convention: world_view = w2c^T
        z = (self.xyz @ w2c[:3, :3].T + w2c[:3, 3])[:, 2:3]
        cols = torch.cat([z, torch.ones_like(z), torch.zeros_like(z)], 1)
        sett = GaussianRasterizationSettings(
            image_height=cam["H"],
            image_width=cam["W"],
            tanfovx=cam["tanx"],
            tanfovy=cam["tany"],
            bg=torch.zeros(3, device=self.device),
            scale_modifier=1.0,
            viewmatrix=cam["world_view"],
            projmatrix=cam["full_proj"],
            sh_degree=0,
            campos=cam["center"],
            prefiltered=False,
            debug=False,
        )
        screen = torch.zeros_like(self.xyz, requires_grad=True)
        img, _ = GaussianRasterizer(sett)(
            means3D=self.xyz,
            means2D=screen,
            shs=None,
            colors_precomp=cols,
            opacities=torch.sigmoid(self.opacity),
            scales=torch.exp(self.scaling),
            rotations=F.normalize(self.rotation),
            cov3D_precomp=None,
        )
        alpha = img[1:2]
        return img[0:1] / alpha.clamp_min(1e-4), alpha

    @torch.no_grad()
    def render_alpha(self, cam):
        """[1, H, W] accumulated opacity of the Gaussians at every pixel (1 - transmittance): white colours on a black background."""
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

        sett = GaussianRasterizationSettings(
            image_height=cam["H"],
            image_width=cam["W"],
            tanfovx=cam["tanx"],
            tanfovy=cam["tany"],
            bg=torch.zeros(3, device=self.device),
            scale_modifier=1.0,
            viewmatrix=cam["world_view"],
            projmatrix=cam["full_proj"],
            sh_degree=0,
            campos=cam["center"],
            prefiltered=False,
            debug=False,
        )
        img, _ = GaussianRasterizer(sett)(
            means3D=self.xyz,
            means2D=torch.zeros_like(self.xyz),
            shs=None,
            colors_precomp=torch.ones(len(self.xyz), 3, device=self.device),
            opacities=torch.sigmoid(self.opacity),
            scales=torch.exp(self.scaling),
            rotations=F.normalize(self.rotation),
            cov3D_precomp=None,
        )
        return img[:1]

    def centres(self, min_opacity=0.05):
        m = torch.sigmoid(self.opacity).squeeze() > min_opacity
        return self.xyz[m].detach().cpu().numpy()
