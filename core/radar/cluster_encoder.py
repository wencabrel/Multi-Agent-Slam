"""Cluster-aware feature encoder (Super4DR §III-B1, Eqs. 2-4).

Design: docs/design/cluster_encoder.md (revised by docs/decisions/0009). Paper:
arXiv:2512.09608v2. Layer structure from upstream CAO-RONet (same authors, @6e02682):
multi-scale set conv (`MultiScaleEncoder`/`PointLocalFeature`) and PointPWC-style cost volume
with WeightNet weighted sums (`FeatureCorrelator`, `WeightNet`), without CAO-RONet's
Mamba / feature-similarity additions, which Super4DR does not describe.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

SCALES = ((2.0, 4), (4.0, 8), (8.0, 16), (16.0, 32))  # (radius m, nsample), upstream
SA_MLP = (32, 32, 64)
SA_MLP2 = (64, 64, 64)
COST_K = 8  # upstream FeatureCorrelator(8, ...)
WEIGHTNET_HIDDEN = (8, 8)  # upstream WeightNet default


# ----------------------------------------------------------------------------- neighbourhoods
def ball_query(
    xyz: torch.Tensor, centers: torch.Tensor, radius: float, nsample: int
) -> torch.Tensor:
    """pointnet2 ball_query semantics: for each center, the first `nsample` points (in index
    order) with squared distance < radius^2, padded with the first one found.
    xyz [B, N, 3], centers [B, M, 3] -> idx [B, M, nsample] (int64)."""
    d2 = torch.cdist(centers, xyz).pow(2)  # [B, M, N]
    n = xyz.shape[1]
    inside = d2 < radius * radius
    order = torch.arange(n, device=xyz.device).expand_as(d2)
    key = torch.where(inside, order, torch.full_like(order, n))  # outside -> sorts last
    idx = key.sort(dim=-1).values[..., :nsample]
    first = idx[..., :1]
    if (first == n).any():
        raise ValueError("a center has no point within the radius (centers must be in xyz)")
    return torch.where(idx == n, first.expand_as(idx), idx)


def knn(xyz: torch.Tensor, centers: torch.Tensor, k: int) -> torch.Tensor:
    """k nearest points (3-D) of each center. xyz [B, N, 3], centers [B, M, 3] -> [B, M, k]."""
    return torch.cdist(centers, xyz).topk(k, dim=-1, largest=False).indices


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B, N, C], idx [B, M, K] -> [B, M, K, C]."""
    b, m, k = idx.shape
    flat = idx.reshape(b, m * k, 1).expand(-1, -1, x.shape[-1])
    return x.gather(1, flat).reshape(b, m, k, x.shape[-1])


# ----------------------------------------------------------------------------- Block A
class PointLocalFeature(nn.Module):
    """One scale of upstream PointLocalFeature: ball query, [f ⊕ Δxyz] -> conv/BN/ReLU stack,
    max over neighbours, second conv/BN/ReLU stack."""

    def __init__(self, radius: float, nsample: int, in_feat: int):
        super().__init__()
        self.radius, self.nsample = radius, nsample
        layers, last = [], in_feat + 3
        for out in SA_MLP:
            layers += [nn.Conv2d(last, out, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU()]
            last = out
        self.mlp = nn.Sequential(*layers)
        layers2 = []
        for out in SA_MLP2:
            layers2 += [nn.Conv1d(last, out, 1, bias=False), nn.BatchNorm1d(out), nn.ReLU()]
            last = out
        self.mlp2 = nn.Sequential(*layers2)

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        idx = ball_query(xyz, xyz, self.radius, self.nsample)  # [B, N, S]
        g = torch.cat([gather(feat, idx), gather(xyz, idx) - xyz.unsqueeze(2)], -1)  # [B,N,S,C+3]
        g = self.mlp(g.permute(0, 3, 1, 2))  # [B, C', N, S]
        g = g.max(dim=-1).values  # [B, C', N]
        return self.mlp2(g).transpose(1, 2)  # [B, N, 64]


class MultiScalePointFeature(nn.Module):
    """F = concat over the 4 upstream scales -> [B, N, 4*64 = 256]."""

    def __init__(self, in_feat: int = 2):
        super().__init__()
        self.scales = nn.ModuleList([PointLocalFeature(r, s, in_feat) for r, s in SCALES])
        self.out_dim = len(SCALES) * SA_MLP2[-1]

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        return torch.cat([m(xyz, feat) for m in self.scales], dim=-1)


# ----------------------------------------------------------------------------- Block B
def pool_per_cluster(f: torch.Tensor, xyz: torch.Tensor, cid: torch.Tensor, l_max: int):
    """Eq. 2: F_c = mean_{i in C_c} F_i, X_c = mean_{i in C_c} X_i.
    f [B,N,D], xyz [B,N,3], cid [B,N] -> (F_c [B,L,D], X_c [B,L,3], mask [B,L])."""
    b, n, d = f.shape
    cnt = torch.zeros(b, l_max, device=f.device).scatter_add_(
        1, cid, torch.ones_like(cid, dtype=f.dtype)
    )
    fc = torch.zeros(b, l_max, d, device=f.device, dtype=f.dtype).scatter_add_(
        1, cid.unsqueeze(-1).expand(-1, -1, d), f
    )
    xc = torch.zeros(b, l_max, 3, device=f.device, dtype=f.dtype).scatter_add_(
        1, cid.unsqueeze(-1).expand(-1, -1, 3), xyz
    )
    mask = cnt > 0
    denom = cnt.clamp(min=1).unsqueeze(-1)
    return fc / denom, xc / denom, mask


class ClusterFeatureGenerator(nn.Module):
    """Eqs. 2-3: per-cluster mean of features and coordinates, two 1x1 convs, scatter back."""

    def __init__(self, d: int):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(d + 3, d, 1), nn.ReLU(), nn.Conv1d(d, d, 1))

    def forward(self, f, xyz, cid, l_max):
        fc, xc, mask = pool_per_cluster(f, xyz, cid, l_max)
        z = self.conv(torch.cat([fc, xc], -1).transpose(1, 2)).transpose(1, 2)  # [B, L, D]
        z = z * mask.unsqueeze(-1)  # padded clusters carry nothing
        h = z.gather(1, cid.unsqueeze(-1).expand(-1, -1, z.shape[-1]))  # Eq. 3 scatter [B,N,D]
        return h, fc, xc, mask


# ----------------------------------------------------------------------------- Block C
class WeightNet(nn.Module):
    """Upstream WeightNet(in, out, hidden=[8, 8], bn=False): ReLU after every layer."""

    def __init__(self, out: int, in_ch: int = 3):
        super().__init__()
        layers, last = [], in_ch
        for h in (*WEIGHTNET_HIDDEN, out):
            layers += [nn.Conv2d(last, h, 1), nn.ReLU()]
            last = h
        self.net = nn.Sequential(*layers)

    def forward(self, rel: torch.Tensor) -> torch.Tensor:  # [B, M, K, 3] -> [B, M, K, out]
        return self.net(rel.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class CostVolume(nn.Module):
    """Eq. 4 + PointPWC point-to-patch and patch-to-patch weighted sums (k = 8)."""

    def __init__(self, d: int, k: int = COST_K):
        super().__init__()
        self.k = k
        layers, last = [], 4 * d + 3
        for out in (d, d, d):
            layers += [nn.Conv2d(last, out, 1), nn.LeakyReLU(0.1)]
            last = out
        self.mlp = nn.Sequential(*layers)
        self.w_p2p = WeightNet(d)
        self.w_patch = WeightNet(d)

    def compute_cost(self, xs, xt, fs, ft, hs, ht, idx):
        """Eq. 4: Cost(p_i^s, p_j^t) = MLP(f_i^s ⊕ f_j^t ⊕ h_i^s ⊕ h_j^t ⊕ (x_i^s - x_j^t))."""
        k = idx.shape[-1]
        rep = lambda a: a.unsqueeze(2).expand(-1, -1, k, -1)  # noqa: E731
        z = torch.cat(
            [rep(fs), gather(ft, idx), rep(hs), gather(ht, idx), rep(xs) - gather(xt, idx)], -1
        )
        return self.mlp(z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)  # [B, N, k, D]

    def forward(self, xs, xt, fs, ft, hs, ht):
        idx = knn(xt, xs, self.k)  # source -> target neighbours
        cost = self.compute_cost(xs, xt, fs, ft, hs, ht, idx)
        w = self.w_p2p(gather(xt, idx) - xs.unsqueeze(2))
        cost_point = (w * cost).sum(2)  # point-to-patch [B, N, D]
        idx_s = knn(xs, xs, self.k)  # source -> source neighbours (includes itself)
        w2 = self.w_patch(gather(xs, idx_s) - xs.unsqueeze(2))
        return (w2 * gather(cost_point, idx_s)).sum(2)  # patch-to-patch -> M [B, N, D]


# ----------------------------------------------------------------------------- module
@dataclass
class EncoderOutputs:
    f_src: torch.Tensor  # [B, N, D]
    f_tgt: torch.Tensor
    cluster_feat_src: torch.Tensor  # [B, L_max, D]
    cluster_cent_src: torch.Tensor  # [B, L_max, 3]
    cluster_mask_src: torch.Tensor  # [B, L_max] bool
    cluster_feat_tgt: torch.Tensor
    cluster_cent_tgt: torch.Tensor
    cluster_mask_tgt: torch.Tensor
    h_src: torch.Tensor  # [B, N, D]
    h_tgt: torch.Tensor
    motion: torch.Tensor  # [B, N, D]


POS_SCALE = 50.0  # m; absolute-position channels are x / POS_SCALE (= the L_co r_max)


class ClusterAwareEncoder(nn.Module):
    def __init__(
        self, in_dim: int = 5, feature_dim: int = 256, n_patch: int = COST_K, pos_feat: bool = False
    ):
        super().__init__()
        if in_dim != 5:
            raise ValueError("points are (x, y, z, rrv, rcs): in_dim must be 5")
        # pos_feat (our choice, off = paper §III-A f = (RRV, RCS)): append absolute position to f.
        # Phase 2 finding: with relative-only features the pooled pose head cannot recover rotation
        # (displacement = omega x position, the position is never seen): yaw slope 0.06.
        self.pos_feat = pos_feat
        self.point_feat = MultiScalePointFeature(in_feat=5 if pos_feat else 2)
        if self.point_feat.out_dim != feature_dim:
            raise ValueError(f"feature_dim must be {self.point_feat.out_dim} (4 scales x 64)")
        self.cluster_gen = ClusterFeatureGenerator(feature_dim)
        self.cost = CostVolume(feature_dim, n_patch)

    def _f(self, points: torch.Tensor) -> torch.Tensor:
        f = points[..., 3:5]
        return torch.cat([f, points[..., :3] / POS_SCALE], -1) if self.pos_feat else f

    def forward(self, src, tgt) -> EncoderOutputs:
        xs, xt = src.points[..., :3], tgt.points[..., :3]
        fs = self.point_feat(xs, self._f(src.points))
        ft = self.point_feat(xt, self._f(tgt.points))
        l_max = int(max(src.n_clusters.max(), tgt.n_clusters.max()))
        hs, fcs, xcs, ms = self.cluster_gen(fs, xs, src.cluster_ids, l_max)
        ht, fct, xct, mt = self.cluster_gen(ft, xt, tgt.cluster_ids, l_max)
        motion = self.cost(xs, xt, fs, ft, hs, ht)
        return EncoderOutputs(fs, ft, fcs, xcs, ms, fct, xct, mt, hs, ht, motion)
