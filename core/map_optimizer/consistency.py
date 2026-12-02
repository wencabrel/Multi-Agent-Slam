"""Design: docs/design/map_optimizer.md

Multi-view geometric consistency filter for dense monocular-depth seeds (own algorithm, classical MVS depth-map fusion applied to radar-anchored monocular depth).

Measured defect (NTU, 2026-12-02): merging the seeds of images within +-3.4 m of travel lowers the PSNR of a render by 3.1 dB even with ground-truth poses (cp), and 3.95 dB with odometry poses (loop2):
single-image depth disagrees between views (edges, thin structures, view-dependent errors), and per-image scale / affine anchoring (no change) or pose refinement (no change) cannot fix that.

A seed (pixel u, v of image i with depth d) is projected into every neighbouring image j (|i - j| <= window); where the projection lands on a valid pixel of j, the depth of j there is compared with the
projected depth z.  The seed AGREES with j if |depth_j - z| <= rel_tol * z.  It is kept if it agrees with at least `min_agree` neighbours, or if fewer than `min_seen` neighbours can see it at all (no evidence
against it: near-field points leaving the view, the first and last images of a pass).

Measured outcome (loop2, 2026-12-02): NO improvement on the no-training merge test.  Filtering removed 25-40 % of the near-field pixels; held-out PSNR at k = 8 went from 12.92 to 12.1-12.2 (holes in the render), SSIM from 0.347 to about 0.36.  Kept for reference and as an MVS-style building block, not as a fix.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def consistent_mask(depth: torch.Tensor, valid: torch.Tensor, world_cam: torch.Tensor, K, stride: int = 4, window: int = 4, rel_tol: float = 0.08, min_agree: int = 2, min_seen: int = 2):
    """depth [N, H, W] metres, valid [N, H, W] bool, world_cam [N, 4, 4] (world <- camera, OpenCV), K 3x3 -> (keep [N, H/stride, W/stride] bool over the strided pixel grid, stats dict)."""
    N, H, W = depth.shape
    dev = depth.device
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    vs, us = torch.meshgrid(torch.arange(0, H, stride, device=dev), torch.arange(0, W, stride, device=dev), indexing="ij")
    gh, gw = vs.shape
    ray = torch.stack([(us.float() - cx) / fx, (vs.float() - cy) / fy, torch.ones_like(us, dtype=torch.float32)], -1).reshape(-1, 3)      # [M, 3]
    d_s = depth[:, vs, us].reshape(N, -1)                                                                                            # [N, M]
    v_s = valid[:, vs, us].reshape(N, -1)
    R, t = world_cam[:, :3, :3].float(), world_cam[:, :3, 3].float()
    agree = torch.zeros(N, d_s.shape[1], dtype=torch.int32, device=dev)
    seen = torch.zeros_like(agree)
    for i in range(N):
        Xw = (R[i] @ (ray * d_s[i][:, None]).T).T + t[i]                                                                              # [M, 3] in the world
        for j in range(max(0, i - window), min(N, i + window + 1)):
            if j == i:
                continue
            Xj = (R[j].T @ (Xw - t[j]).T).T
            z = Xj[:, 2]
            u = Xj[:, 0] / z.clamp_min(1e-3) * fx + cx
            v = Xj[:, 1] / z.clamp_min(1e-3) * fy + cy
            inb = (z > 1.0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            ui, vi = u.round().long().clamp(0, W - 1), v.round().long().clamp(0, H - 1)
            vj = valid[j][vi, ui] & inb
            dj = depth[j][vi, ui]
            seen[i] += vj.int()
            agree[i] += (vj & ((dj - z).abs() <= rel_tol * z)).int()
    keep = v_s & ((agree >= min_agree) | (seen < min_seen))
    stats = {"valid": float(v_s.float().mean()), "kept_of_valid": float((keep.float().sum() / v_s.float().sum().clamp_min(1)).item()), "median_seen": float(seen[v_s].float().median()) if v_s.any() else 0.0,
             "median_agree": float(agree[v_s].float().median()) if v_s.any() else 0.0}
    return keep.reshape(N, gh, gw), stats
