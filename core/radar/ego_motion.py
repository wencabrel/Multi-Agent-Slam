"""Ego-motion decoder (Super4DR §III-B2, Eqs. 5-6, Fig. 3).

Design: docs/design/ego_motion.md (revised by docs/decisions/0009). Paper: arXiv:2512.09608v2.

Source per element (GUIDELINE rule 1: paper, then upstream CAO-RONet @6e02682, else "our choice"):
  * max-pool M -> M_g in R^D; GRU merges M_g with the history; M_hat = concat[M || GRU] in R^{N x 2D}
    (paper text and shapes; upstream `torch.cat((prop_features, gfeat_new_expand))`)
  * Eq. 5  W = SoftMax_N(Conv(F ⊕ M)), a 1x1 conv 2D -> 1 (paper)
  * Eq. 6  R, t = Conv(sum_i W_i M_hat_i): two heads 2D -> 256 -> 128 -> 4 / 3, LeakyReLU(0.1), no
    BatchNorm (upstream `mp_q` / `mp_t`, `use_bn = False`); unit quaternion (w, x, y, z), normalised
    as upstream, then quaternion -> matrix
  * GRU hidden size 128 with linear projections D <-> hidden: our choice (paper silent, ADR 0009)
  * uncertainty head (Fig. 3 only, no equation): excluded from the reproduction model, off by
    default (ADR 0009 decision 3)
  * init_identity: our choice, off by default (upstream uses default initialisation)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

LEAKY = 0.1  # upstream LEAKY_RATE
HEAD = (256, 128)  # upstream mp_q / mp_t hidden widths
L_SEQ = 5  # training unroll length, upstream mini_clip_len (paper: "L-length segments")


@dataclass
class EgoMotionOutputs:
    R: torch.Tensor  # [B, 3, 3] rotation, orthonormal, det +1
    t: torch.Tensor  # [B, 3]
    T: torch.Tensor  # [B, 4, 4] SE(3) homogeneous
    q: torch.Tensor  # [B, 4] unit quaternion (w, x, y, z)
    weights: torch.Tensor  # [B, N] Eq. 5, sums to 1 over N
    hidden: torch.Tensor  # [B, gru_hidden] updated GRU state
    sigma: torch.Tensor | None = None  # [B, 6] log-variance (rx, ry, rz, tx, ty, tz) if enabled


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """(w, x, y, z) [B, 4] -> R [B, 3, 3]; upstream CAO-RONet `quat2mat` (s = 2 / |q|^2)."""
    w, x, y, z = q.unbind(-1)
    s = 2.0 / (q * q).sum(-1)
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    xx, xy, xz = x * x * s, x * y * s, x * z * s
    yy, yz, zz = y * y * s, y * z * s, z * z * s
    return torch.stack(
        [
            1 - (yy + zz), xy - wz, xz + wy,
            xy + wz, 1 - (xx + zz), yz - wx,
            xz - wy, yz + wx, 1 - (xx + yy),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)  # fmt: skip


def se3(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    T = torch.zeros(*R.shape[:-2], 4, 4, dtype=R.dtype, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def assert_se3(T: torch.Tensor, atol: float = 1e-5) -> None:
    """SE(3) invariants (design doc); for tests and debug runs, not the training loop."""
    R = T[..., :3, :3]
    eye = torch.eye(3, dtype=T.dtype, device=T.device).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=atol), "R not orthonormal"
    assert torch.allclose(torch.linalg.det(R), torch.ones_like(T[..., 0, 0]), atol=atol), "det"
    assert torch.isfinite(T).all(), "non-finite pose"
    assert (T[..., 3, :3] == 0).all() and (T[..., 3, 3] == 1).all(), "bottom row"


def _head(d_in: int, d_out: int) -> nn.Sequential:
    layers, last = [], d_in
    for h in HEAD:
        layers += [nn.Linear(last, h), nn.LeakyReLU(LEAKY)]  # == upstream 1x1 Conv1d on [B, 1, C]
        last = h
    layers.append(nn.Linear(last, d_out))
    return nn.Sequential(*layers)


class EgoMotionDecoder(nn.Module):
    def __init__(
        self,
        feature_dim: int = 256,
        gru_hidden: int = 128,
        history_len: int = L_SEQ,
        uncertainty: bool = False,
        init_identity: bool = False,
    ):
        super().__init__()
        d = feature_dim
        self.feature_dim, self.gru_hidden, self.history_len = d, gru_hidden, history_len
        self.proj_in = nn.Linear(d, gru_hidden)
        self.gru = nn.GRUCell(gru_hidden, gru_hidden)
        self.proj_out = nn.Linear(gru_hidden, d)
        self.weight_head = nn.Conv1d(2 * d, 1, 1)  # Eq. 5
        self.rot_head = _head(2 * d, 4)  # Eq. 6, quaternion
        self.trans_head = _head(2 * d, 3)  # Eq. 6
        self.uncertainty_head = _head(2 * d, 6) if uncertainty else None
        if init_identity:  # our choice: start at the identity pose (q = (1,0,0,0), t = 0)
            for h, b in ((self.rot_head, (1.0, 0.0, 0.0, 0.0)), (self.trans_head, (0.0,) * 3)):
                nn.init.zeros_(h[-1].weight)
                with torch.no_grad():
                    h[-1].bias.copy_(torch.tensor(b))

    def reset_hidden(self, batch_size: int, device=None) -> torch.Tensor:
        return torch.zeros(batch_size, self.gru_hidden, device=device)

    def forward(
        self, f_src: torch.Tensor, motion: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> EgoMotionOutputs:
        if f_src.shape != motion.shape or f_src.shape[-1] != self.feature_dim:
            raise ValueError(f"f_src {tuple(f_src.shape)} / motion {tuple(motion.shape)} vs D")
        b, n, _ = motion.shape
        if hidden is None:
            hidden = self.reset_hidden(b, motion.device)
        m_g = motion.max(dim=1).values  # [B, D]
        hidden = self.gru(self.proj_in(m_g), hidden)  # temporal fusion
        g = self.proj_out(hidden)  # [B, D]
        m_hat = torch.cat([motion, g.unsqueeze(1).expand(-1, n, -1)], dim=-1)  # [B, N, 2D]
        logits = self.weight_head(torch.cat([f_src, motion], -1).transpose(1, 2)).squeeze(1)
        w = torch.softmax(logits, dim=-1)  # Eq. 5, [B, N]
        agg = (w.unsqueeze(-1) * m_hat).sum(dim=1)  # [B, 2D]
        q = self.rot_head(agg)
        q = q / (torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-10) + 1e-10)  # upstream
        R = quat_to_matrix(q)
        t = self.trans_head(agg)
        sigma = self.uncertainty_head(agg) if self.uncertainty_head is not None else None
        return EgoMotionOutputs(R, t, se3(R, t), q, w, hidden, sigma)
