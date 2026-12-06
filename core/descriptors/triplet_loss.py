"""Step 5.4 triplet loss (margin 0.3, GUIDELINE §6).

Design: docs/design/cluster_descriptor.md (steps 5.2, 5.4, 5.5); recipe in ADR 0016.

Squared-L2 triplet loss on R^D L2-normalised descriptors (R^128 from step 5.2 or R^512 after the
NetVLAD pool). margin is fixed by the guideline; the hard-negative choice (same-frame vs far) is
step 5.3's responsibility. Mean reduction over the batch.
"""

from __future__ import annotations

from torch import Tensor

MARGIN = 0.3  # GUIDELINE §6


def triplet_loss(
    anchor: Tensor, positive: Tensor, negative: Tensor, margin: float = MARGIN
) -> Tensor:
    """Squared-L2 triplet.  a, p, n: [..., D]  -> scalar."""
    if anchor.shape != positive.shape or anchor.shape != negative.shape:
        raise ValueError(
            f"shapes differ: a={tuple(anchor.shape)} p={tuple(positive.shape)} n={tuple(negative.shape)}"
        )
    d_ap = (anchor - positive).pow(2).sum(-1)
    d_an = (anchor - negative).pow(2).sum(-1)
    return (d_ap - d_an + margin).clamp_min(0.0).mean()
