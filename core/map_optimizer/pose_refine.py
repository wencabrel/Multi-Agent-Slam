"""Design: docs/design/map_optimizer.md

Radar-anchored photometric pose refinement (own algorithm).

Problem (measured on NTU, 2026-12-02): pixel-level multi-view consistency needs camera poses accurate to a few centimetres.  Merging the seeds of 17 consecutive images (about 8 m of road) costs
1.9 dB with ground-truth poses (cp) but 3.95 dB with the radar-inertial odometry poses (loop2), so relative pose error between frames, not depth error, dominates the loss of the map.
Fusion fixes cross-session alignment at metre level; it does not make a pass photometrically consistent.

Method: every image i gets a 6-DoF correction delta_i (right-multiplied on its camera pose).  Pixels of image i are back-projected with the radar-anchored metric depth (valid pixels only: no sky, no
saturated far field), moved to image j by the current poses and sampled there; the robust photometric difference over neighbouring pairs (|i - j| <= window) is minimised over all deltas.  A weak prior
keeps the deltas near zero (the fused / radar-anchored pose stays the reference) and a smoothness term couples consecutive images.  Coarse to fine (image pyramid).  Output: refined poses.

Measured outcome (loop2, 2026-12-02): recovers perturbed poses on a synthetic scene (5.2 cm -> 1.7 cm relative error) but gave NO improvement on real images: median change 12 cm / 0.6 deg, photometric residual 0.0083 -> 0.0081, merge-test PSNR at k = 8 12.92 -> 12.96.  A fair comparison on cp with ground-truth poses over the same distance (+-3.4 m) loses 3.1 dB vs 3.95 dB with odometry poses: pose error explains only about 0.85 dB, the rest is monocular depth inconsistency.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """axis-angle [N, 3] -> rotation [N, 3, 3] (Rodrigues, stable at small angles)."""
    th = w.norm(dim=1, keepdim=True).clamp_min(1e-9)
    k = w / th
    K = torch.zeros(len(w), 3, 3, device=w.device, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = (
        -k[:, 2],
        k[:, 1],
        k[:, 2],
        -k[:, 0],
        -k[:, 1],
        k[:, 0],
    )
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=w.device, dtype=w.dtype)[None] + s * K + (1 - c) * (K @ K)


def apply_delta(R0: torch.Tensor, t0: torch.Tensor, delta: torch.Tensor):
    """camera-local perturbation: R = R0 exp(w), t = t0 + R0 dt  (delta = [N, 6] = (w, dt))."""
    R = R0 @ so3_exp(delta[:, :3])
    t = t0 + (R0 @ delta[:, 3:, None])[..., 0]
    return R, t


def _pyramid(img: torch.Tensor, level: int):
    return F.avg_pool2d(img, 2**level) if level > 0 else img


def refine(
    world_cam: np.ndarray,
    images: torch.Tensor,
    depth: torch.Tensor,
    valid: torch.Tensor,
    K: np.ndarray,
    window: int = 4,
    levels=(2, 1),
    iters=(150, 100),
    n_pix: int = 3000,
    prior=(0.15, 0.01),
    smooth=(0.05, 0.003),
    seed: int = 0,
    log=None,
    lr=0.005,
):
    """world_cam [N, 4, 4] (OpenCV, world <- camera); images [N, 3, H, W] float in [0, 1] (undistorted, same K); depth [N, H, W] metric (radar-anchored); valid [N, H, W] bool.
    prior = (sigma_t m, sigma_r rad) of the correction; smooth = (sigma_t, sigma_r) of the change between consecutive images.  -> refined world_cam [N, 4, 4] and the deltas [N, 6].
    """
    dev = images.device
    N, _, H, W = images.shape
    R0 = torch.tensor(world_cam[:, :3, :3], dtype=torch.float32, device=dev)
    t0 = torch.tensor(world_cam[:, :3, 3], dtype=torch.float32, device=dev)
    delta = torch.zeros(N, 6, device=dev, requires_grad=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    pairs = [
        (i, j)
        for i in range(N)
        for j in range(max(0, i - window), min(N, i + window + 1))
        if j != i
    ]
    pi = torch.tensor([p[0] for p in pairs], device=dev)
    pj = torch.tensor([p[1] for p in pairs], device=dev)
    for lv, nit in zip(levels, iters):
        s = 2**lv
        Hs, Ws = H // s, W // s
        imgs = _pyramid(images, lv)
        dep = F.avg_pool2d(depth[:, None], s)[:, 0] if lv > 0 else depth
        val = (F.avg_pool2d(valid[:, None].float(), s)[:, 0] > 0.99) if lv > 0 else valid
        fx, fy, cx, cy = K[0, 0] / s, K[1, 1] / s, K[0, 2] / s, K[1, 2] / s
        # per image: a fixed random subset of valid pixels (its own, used whenever it is the source of a pair)
        pix = []
        for i in range(N):
            v = torch.nonzero(val[i].reshape(-1)).squeeze(1).cpu()
            sel = v[torch.randperm(len(v), generator=g)[:n_pix]] if len(v) > 0 else v
            if len(sel) < n_pix:  # pad (repeat) so all rows have n_pix entries
                sel = (
                    torch.cat(
                        [
                            sel,
                            sel[
                                torch.randint(0, max(len(sel), 1), (n_pix - len(sel),), generator=g)
                            ],
                        ]
                    )
                    if len(sel)
                    else torch.zeros(n_pix, dtype=torch.long)
                )
            pix.append(sel)
        pix = torch.stack(pix).to(dev)  # [N, n_pix] flat indices
        vv, uu = pix // Ws, pix % Ws
        d = torch.gather(dep.reshape(N, -1), 1, pix)  # [N, n_pix]
        ray = torch.stack(
            [(uu.float() - cx) / fx, (vv.float() - cy) / fy, torch.ones_like(d)], -1
        )  # [N, n_pix, 3]
        pc = ray * d[..., None]
        col_i = torch.stack(
            [torch.gather(imgs[:, c].reshape(N, -1), 1, pix) for c in range(3)], -1
        )  # [N, n_pix, 3]
        ok_i = torch.gather(val.reshape(N, -1), 1, pix) & (d > 1.0)
        opt = torch.optim.Adam([delta], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, nit, eta_min=lr * 0.1)
        for it in range(nit):
            opt.zero_grad()
            R, t = apply_delta(R0, t0, delta)
            Ri, ti, Rj, tj = R[pi], t[pi], R[pj], t[pj]
            Xw = (Ri @ pc[pi].transpose(1, 2)).transpose(1, 2) + ti[:, None]
            Xj = (Rj.transpose(1, 2) @ (Xw - tj[:, None]).transpose(1, 2)).transpose(1, 2)
            zj = Xj[..., 2].clamp_min(1e-3)
            u = Xj[..., 0] / zj * fx + cx
            v = Xj[..., 1] / zj * fy + cy
            inb = (u > 1) & (u < Ws - 2) & (v > 1) & (v < Hs - 2) & (Xj[..., 2] > 1.0)
            grid = torch.stack([2 * u / (Ws - 1) - 1, 2 * v / (Hs - 1) - 1], -1)[
                :, None
            ]  # [P, 1, n_pix, 2]
            tgt = F.grid_sample(
                imgs[pj], grid, mode="bilinear", padding_mode="border", align_corners=True
            )[:, :, 0].transpose(
                1, 2
            )  # [P, n_pix, 3]
            r = (tgt - col_i[pi]).abs().mean(-1)
            m = (inb & ok_i[pi]).float()
            photo = (
                F.huber_loss(r, torch.zeros_like(r), reduction="none", delta=0.1) * m
            ).sum() / m.sum().clamp_min(1.0)
            reg = (delta[:, 3:] ** 2).mean() / prior[0] ** 2 + (delta[:, :3] ** 2).mean() / prior[
                1
            ] ** 2
            dd = delta[1:] - delta[:-1]
            sm = (dd[:, 3:] ** 2).mean() / smooth[0] ** 2 + (dd[:, :3] ** 2).mean() / smooth[1] ** 2
            loss = photo * 100.0 + 0.01 * reg + 0.01 * sm
            loss.backward()
            opt.step()
            sched.step()
            if log and (it % 50 == 0 or it == nit - 1):
                log(
                    f"  level 1/{s}: it {it:3d} photometric {float(photo):.4f} (pairs used {int(m.sum())}) |dt| median {float(delta[:, 3:].norm(dim=1).median()):.3f} m, |dw| median {float(delta[:, :3].norm(dim=1).median()) * 57.3:.2f} deg"
                )
    with torch.no_grad():
        R, t = apply_delta(R0, t0, delta)
    out = np.tile(np.eye(4), (N, 1, 1))
    out[:, :3, :3], out[:, :3, 3] = R.cpu().numpy(), t.cpu().numpy()
    return out, delta.detach().cpu().numpy()
