"""Step 5.2: descriptor head on frozen Phase 2 encoder features.

Design: docs/design/cluster_descriptor.md (open questions answered in ADR 0011 D1-D7;
MLP shape and encoder-checkpoint choice fixed in ADR 0014).

The head takes the Phase 2 encoder's per-cluster features F_c in R^256 (EncoderOutputs.
cluster_feat_src, Eqs. 2-3 of the Super4DR paper) and emits an L2-normalised R^128
cluster descriptor. The encoder is frozen; training the head and populating the descriptor
database are step 5.4 (triplet_loss) and step 5.5 (place_recognition).

Shape: `256 -> LayerNorm -> Linear 256 -> ReLU -> Linear 128 -> L2-normalise` (ADR 0014).
"""

from __future__ import annotations

from torch import Tensor, nn

IN_DIM = 256
HIDDEN_DIM = 256
OUT_DIM = 128


class ClusterDescriptor(nn.Module):
    """[..., 256] -> [..., 128], L2-normalised on the last dimension.

    Works on per-frame (EncoderOutputs.cluster_feat_src, shape [B, L_max, 256]) or on the
    persistence-weighted means that persistent clusters feed in (`persistent.md` step 5.1).
    The head is dimension-preserving in batch and cluster axes: accepts any leading shape.
    """

    def __init__(
        self, in_dim: int = IN_DIM, hidden_dim: int = HIDDEN_DIM, out_dim: int = OUT_DIM
    ) -> None:
        super().__init__()
        if in_dim != IN_DIM:
            raise ValueError(f"in_dim must be {IN_DIM} (Phase 2 encoder feature_dim); got {in_dim}")
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, cluster_feat: Tensor) -> Tensor:
        if cluster_feat.shape[-1] != IN_DIM:
            raise ValueError(f"last dim must be {IN_DIM}; got {tuple(cluster_feat.shape)}")
        d = self.net(cluster_feat)
        return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
