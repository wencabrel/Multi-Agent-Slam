"""Step 5.4 global descriptor: NetVLAD-style pool over cluster descriptors.

Design: docs/design/cluster_descriptor.md; NetVLAD K and the 2048 -> 512 projection fixed in ADR
0014 (step 5.2) and ADR 0016 (step 5.4). The guideline specifies NetVLAD-style -> R^512 (§6).

Input: per-cluster descriptors d_i in R^128 (output of ClusterDescriptor) for one scan, with a mask
for valid clusters.  Output: scan-level descriptor in R^512, L2-normalised.

K = 16 is our choice (ADR 0016): radar scans have 200-600 clusters/scan here, fewer distinct
structural modes than LiDAR urban scenes (where K = 64 is standard).  Raw VLAD dim 16 x 128 = 2048
is projected to 512 by a single linear layer with no hidden layer.

Implementation follows NetVLAD (Arandjelovic et al., CVPR 2016): soft assignment via a learned
linear layer + softmax; VLAD residuals weighted by assignments; intra-normalisation per cluster;
flatten; L2; linear projection; final L2.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

IN_DIM = 128  # ClusterDescriptor output
N_CLUSTERS = 16  # ADR 0016
OUT_DIM = 512  # GUIDELINE §6 (NetVLAD-style -> R^512)


class NetVLADPool(nn.Module):
    """[..., L, 128] cluster descriptors + [..., L] mask -> [..., 512] L2-normalised scan descriptor."""

    def __init__(
        self, in_dim: int = IN_DIM, n_clusters: int = N_CLUSTERS, out_dim: int = OUT_DIM
    ) -> None:
        super().__init__()
        if in_dim != IN_DIM:
            raise ValueError(f"in_dim must be {IN_DIM} (ClusterDescriptor out); got {in_dim}")
        self.n_clusters = n_clusters
        # Learned soft-assignment: 128 -> K logits
        self.assign = nn.Linear(in_dim, n_clusters)
        # Learned cluster centroids in descriptor space
        self.centroids = nn.Parameter(torch.randn(n_clusters, in_dim) * 0.01)
        # Projection K*D -> 512, L2-normalised (no hidden layer, ADR 0016)
        self.proj = nn.Linear(n_clusters * in_dim, out_dim)

    def forward(self, desc: Tensor, mask: Tensor) -> Tensor:
        """desc [..., L, 128], mask [..., L] bool -> [..., 512]."""
        if desc.shape[-1] != IN_DIM:
            raise ValueError(f"last dim of desc must be {IN_DIM}; got {tuple(desc.shape)}")
        if mask.shape != desc.shape[:-1]:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} must match desc.shape[:-1] {tuple(desc.shape[:-1])}"
            )
        # Soft assignment [..., L, K]
        a = torch.softmax(self.assign(desc), dim=-1) * mask.unsqueeze(-1).to(desc.dtype)
        # VLAD residuals [..., L, K, D]
        res = desc.unsqueeze(-2) - self.centroids  # broadcast over L and K
        # Weighted sum over L -> [..., K, D]
        v = (res * a.unsqueeze(-1)).sum(dim=-3)
        # Intra-normalise per cluster, flatten, L2
        v = F.normalize(v, dim=-1, eps=1e-12)
        v = v.flatten(start_dim=-2)  # [..., K*D]
        v = F.normalize(v, dim=-1, eps=1e-12)
        # Project to 512, final L2
        v = self.proj(v)
        v = F.normalize(v, dim=-1, eps=1e-12)
        return v
