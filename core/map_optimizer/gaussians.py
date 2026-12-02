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
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y), 2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x), 2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], 1)
    return R.reshape(-1, 3, 3)


def _gauss_window(size=11, sigma=1.5, ch=3, device="cuda"):
    g = torch.tensor([math.exp(-((x - size // 2) ** 2) / (2 * sigma**2)) for x in range(size)], device=device)
    g = (g / g.sum())[:, None]
    w = (g @ g.T)[None, None]
    return w.expand(ch, 1, size, size).contiguous()


def ssim(a, b, size=11):
    """a, b [3, H, W] in [0, 1]."""
    a, b = a[None], b[None]
    w = _gauss_window(size, 1.5, a.shape[1], a.device)
    mu1, mu2 = F.conv2d(a, w, padding=size // 2, groups=a.shape[1]), F.conv2d(b, w, padding=size // 2, groups=a.shape[1])
    s11 = F.conv2d(a * a, w, padding=size // 2, groups=a.shape[1]) - mu1**2
    s22 = F.conv2d(b * b, w, padding=size // 2, groups=a.shape[1]) - mu2**2
    s12 = F.conv2d(a * b, w, padding=size // 2, groups=a.shape[1]) - mu1 * mu2
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1**2 + mu2**2 + c1) * (s11 + s22 + c2))).mean()


class GaussianModel:
    def __init__(self, xyz: np.ndarray, rgb: np.ndarray, extent: float, device="cuda"):
        from simple_knn._C import distCUDA2

        self.device, self.extent = device, extent
        p = torch.tensor(xyz, dtype=torch.float32, device=device)
        d2 = torch.clamp_min(distCUDA2(p), 1e-7)
        self.xyz = p.requires_grad_(True)
        self.f_dc = ((torch.tensor(rgb, dtype=torch.float32, device=device) - 0.5) / C0).requires_grad_(True)
        self.scaling = torch.log(torch.sqrt(d2))[:, None].repeat(1, 3).requires_grad_(True)
        rot = torch.zeros(len(p), 4, device=device)
        rot[:, 0] = 1
        self.rotation = rot.requires_grad_(True)
        self.opacity = inv_sigmoid(0.1 * torch.ones(len(p), 1, device=device)).requires_grad_(True)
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
        lr = 0.0 if self.xyz_lr0 == 0.0 else math.exp(math.log(self.xyz_lr0) * (1 - t) + math.log(self.xyz_lr1) * t)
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

    def densify_and_prune(self, grad_thresh=5e-4, min_opacity=0.005, percent_dense=0.01, max_gaussians=6_000_000):
        grads = self.grad_accum / self.denom.clamp_min(1)
        grads[grads.isnan()] = 0.0
        scale_max = torch.exp(self.scaling).max(1).values
        sel = grads.squeeze() >= grad_thresh
        n0 = len(self.xyz)
        if n0 < max_gaussians:
            # clone small, split large
            clone = sel & (scale_max <= percent_dense * self.extent)
            split = sel & (scale_max > percent_dense * self.extent)
            ext = {"xyz": self.xyz[clone].detach(), "f_dc": self.f_dc[clone].detach(), "opacity": self.opacity[clone].detach(), "scaling": self.scaling[clone].detach(), "rotation": self.rotation[clone].detach()}
            if split.any():
                s = torch.exp(self.scaling[split].detach()).repeat(2, 1)
                R = build_rotation(self.rotation[split].detach()).repeat(2, 1, 1)
                off = (R @ (torch.randn(len(s), 3, device=self.device) * s)[..., None])[..., 0]
                ext["xyz"] = torch.cat([ext["xyz"], self.xyz[split].detach().repeat(2, 1) + off])
                ext["f_dc"] = torch.cat([ext["f_dc"], self.f_dc[split].detach().repeat(2, 1)])
                ext["opacity"] = torch.cat([ext["opacity"], self.opacity[split].detach().repeat(2, 1)])
                ext["scaling"] = torch.cat([ext["scaling"], torch.log(s / (0.8 * 2))])
                ext["rotation"] = torch.cat([ext["rotation"], self.rotation[split].detach().repeat(2, 1)])
            n_split_remove = split
            if len(ext["xyz"]):
                self._extend_opt(ext)
            rm = torch.cat([n_split_remove, torch.zeros(len(self.xyz) - n0, dtype=torch.bool, device=self.device)])
            keep = ~rm
            if (~keep).any():
                self._prune_opt(keep)
        # prune
        prune = (torch.sigmoid(self.opacity).squeeze() < min_opacity) | (torch.exp(self.scaling).max(1).values > 0.1 * self.extent)
        if prune.any():
            self._prune_opt(~prune)
        n = len(self.xyz)
        self.grad_accum = torch.zeros(n, 1, device=self.device)
        self.denom = torch.zeros(n, 1, device=self.device)
        self.max_radii = torch.zeros(n, device=self.device)

    def interpolate(self, opacity_thresh=0.3, k=4, dmax=0.6, min_gap=0.12, max_new=150_000):
        """geometry-aware densification (Super4DR Sec. IV-B2, Eq. 28-29): for each opaque Gaussian, its k nearest opaque neighbours within dmax; a new Gaussian at the mean of the neighbours, colour
        interpolated with inverse-distance weights, scale = mean neighbour distance, opacity 0.1, identity rotation.  Placement follows the local geometry, not the rendering gradient (which put the
        gradient-split Gaussians off the surface: precision 0.41 -> 0.29 in the stage-1 baseline).  New centres closer than min_gap to an existing centre are dropped (no redundant points)."""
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
        Pn = P[nb[ok]]                                              # [M, k, 3]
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
        self._extend_opt({
            "xyz": torch.tensor(new, dtype=torch.float32, device=dev), "f_dc": torch.tensor(col, dtype=torch.float32, device=dev),
            "opacity": inv_sigmoid(0.1 * torch.ones(len(new), 1, device=dev)), "scaling": torch.log(torch.tensor(sc, dtype=torch.float32, device=dev))[:, None].repeat(1, 3), "rotation": rot})
        n = len(self.xyz)
        self.grad_accum = torch.zeros(n, 1, device=dev)
        self.denom = torch.zeros(n, 1, device=dev)
        self.max_radii = torch.zeros(n, device=dev)
        return len(new)

    def reset_opacity(self):
        new = inv_sigmoid(torch.clamp_max(torch.sigmoid(self.opacity), 0.01)).detach().clone().requires_grad_(True)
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
        sett = GaussianRasterizationSettings(image_height=cam["H"], image_width=cam["W"], tanfovx=cam["tanx"], tanfovy=cam["tany"], bg=bg, scale_modifier=1.0, viewmatrix=cam["world_view"],
                                             projmatrix=cam["full_proj"], sh_degree=0, campos=cam["center"], prefiltered=False, debug=False)
        screen = torch.zeros_like(self.xyz, requires_grad=True) + 0
        try:
            screen.retain_grad()
        except Exception:
            pass
        img, radii = GaussianRasterizer(sett)(means3D=self.xyz, means2D=screen, shs=self.f_dc[:, None, :], colors_precomp=None, opacities=torch.sigmoid(self.opacity),
                                              scales=torch.exp(self.scaling), rotations=F.normalize(self.rotation), cov3D_precomp=None)
        return img, radii, screen

    def centres(self, min_opacity=0.05):
        m = torch.sigmoid(self.opacity).squeeze() > min_opacity
        return self.xyz[m].detach().cpu().numpy()
