"""Self-supervised losses (Super4DR §III-C, Eqs. 7-19).

Design: docs/design/losses.md (revised by docs/decisions/0009). Paper: arXiv:2512.09608v2.
Notes: docs/paper_notes/super4dr_equations.md. Source per term (GUIDELINE rule 1):

  L_cd  Eqs. 7-8. rho = number of points of the same cloud within the dataset's DBSCAN radius,
        delta = DBSCAN min-points (ADR 0009). Eq. 8 as INTENDED (size-weighted mean
        sum_i n_c(i) d_i / sum_i n_c(i)); the printed form (= plain mean) is the
        `cluster_weighting=False` ablation. Bidirectional (both clouds are clustered).
  L_co  Eqs. 9-11. Columns non-empty in BOTH frames (AND); soft bilinear occupancy with a
        probabilistic OR (our choice, ADR 0009): equals Eq. 10 at cell centres, non-zero gradient.
  L_tg  Eqs. 12-15. Distance-weighted Kabsch on nearest neighbours (one step); T_tg = dT * T is a
        soft label (detached). Selection M by Cauchy-Schwarz divergence of per-point isotropic
        GMMs ([47] He et al., AAAI 2022; closed form after Jenssen et al. 2006), one bandwidth per
        pair (our choice: 0.5 m, measured on a training sequence; Silverman's rule kept as an option,
        too wide on radar). Rotation term in Euler angles
        (consistent with §III-C5; our reading).
  L_ga  (1 - M) * CS divergence (paper text: "when ... M = 0").
  L_fc  Eqs. 16-17: nearest target point positive, FARTHEST target point negative, cosine / tau.
  L_cm  Eqs. 18-19: each T_k is a relative pose; alpha_k = e_k - e_{k-1}, penalty on
        alpha_k - alpha_{k-1} (Euler angles e and translations) with dead zones.

Values the paper does not give (eps, N_s, N_r, r_max, tau, eps_R, eps_t, lambda_cm) are config
values in LossHyperparams, labelled our choice in the design doc.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from core.radar.preprocess_config import DBSCAN_PARAMS

DEFAULT_WEIGHTS = {"cd": 1.0, "co": 1.0, "tg": 1.0, "ga": 1.0, "fc": 1.0, "cm": 1.0}
CRASH_DIR = Path("outputs/crash_debug")


@dataclass
class LossHyperparams:
    dataset: str = "super4dr"  # selects rho radius / delta (DBSCAN parameters, paper §V-B1)
    eps: float = 0.1  # Eq. 7 distance tolerance (m)
    cluster_weighting: bool = True  # Eq. 8 intent; False = as printed (plain mean)
    n_theta: int = 36  # N_s
    n_r: int = 50  # N_r
    r_max: float = 50.0  # m
    soft_occupancy: bool = True  # False = Eq. 10 hard (evaluation only, zero gradient)
    # GMM bandwidth (m); None = Silverman per pair. 0.5 m measured on NTU loop1 (TRAINING split;
    # 25 pairs, GT relative pose): CS minimum at GT (yaw <= 1 deg 0.95, along-track <= 0.5 m 0.95)
    # and gradient toward GT from 2 m and 4 m offsets in 25/25 pairs. Silverman gives 4.4 m on
    # radar scenes and misplaces the minimum along track (<= 0.5 m in 0.35 of pairs).
    sigma: float | None = 0.5
    tau: float = 0.1  # Eq. 17 temperature
    eps_R: float = 0.05  # Eq. 19 dead zone (rad)
    eps_t: float = 0.3  # Eq. 19 dead zone (m)
    lambda_cm: float = 0.1  # Eq. 19 weight (paper: "gradual decay", schedule in the trainer)
    teacher_iters: int = 1  # Eq. 13 Kabsch steps (paper: not given; 1 = literal single step)
    # Eq. 15 weight of the rotation L1 (Euler, radians) against the translation L1 (m). The paper
    # gives no units: 1 = radians; 57.2958 = degrees (1 deg ~ 1 m scale; Phase 2 finding: at 1 the
    # rotation is ~1 % of the label signal and yaw is never learned).
    rot_weight: float = 1.0

    @property
    def rho_radius(self) -> float:
        return DBSCAN_PARAMS[self.dataset][0]

    @property
    def delta(self) -> int:
        return DBSCAN_PARAMS[self.dataset][1]


@dataclass
class LossInputs:
    p_src: torch.Tensor  # [B, N, 3] source xyz (earlier frame)
    p_tgt: torch.Tensor  # [B, N, 3] target xyz
    cluster_src: torch.Tensor  # [B, N] int64
    cluster_tgt: torch.Tensor  # [B, N] int64
    f_src: torch.Tensor  # [B, N, D] backbone features
    f_tgt: torch.Tensor
    R: torch.Tensor  # [B, 3, 3] predicted source -> target
    t: torch.Tensor  # [B, 3]
    R_seq: torch.Tensor | None = None  # [B, L, 3, 3] relative poses k-L+1..k (incl. current)
    t_seq: torch.Tensor | None = None  # [B, L, 3]
    valid_src: torch.Tensor | None = None  # [B, N] bool, False for FPS-duplicate padding
    valid_tgt: torch.Tensor | None = None


@dataclass
class LossOutputs:
    total: torch.Tensor
    cd: torch.Tensor
    co: torch.Tensor
    tg: torch.Tensor
    ga: torch.Tensor
    fc: torch.Tensor
    cm: torch.Tensor
    tg_mask: torch.Tensor  # [B] bool, M of Eq. 14
    diag: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def warp(p: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x -> R x + t, p [B, N, 3]."""
    return p @ R.transpose(-1, -2) + t.unsqueeze(-2)


def matrix_to_euler_zyx(R: torch.Tensor) -> torch.Tensor:
    """R [..., 3, 3] -> (roll, pitch, yaw) [..., 3], R = Rz(yaw) Ry(pitch) Rx(roll)."""
    roll = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    pitch = torch.asin((-R[..., 2, 0]).clamp(-1 + 1e-7, 1 - 1e-7))
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    return torch.stack([roll, pitch, yaw], -1)


def _check(name: str, x: torch.Tensor, inp: LossInputs | None = None) -> torch.Tensor:
    """Crash loudly on NaN/Inf, saving the inputs (design doc: never mask silently)."""
    if not torch.isfinite(x).all():
        CRASH_DIR.mkdir(parents=True, exist_ok=True)
        path = CRASH_DIR / f"{name}_{int(time.time() * 1e3)}.pt"
        if inp is not None:
            torch.save({k: v for k, v in vars(inp).items() if v is not None}, path)
        raise FloatingPointError(f"non-finite {name} (inputs saved to {path})")
    return x


def _ones_like_mask(p: torch.Tensor, m: torch.Tensor | None) -> torch.Tensor:
    return torch.ones(p.shape[:2], dtype=torch.bool, device=p.device) if m is None else m


def nn_dist(a: torch.Tensor, b: torch.Tensor, valid_b: torch.Tensor) -> tuple:
    """For each a_i: distance to and index of its nearest VALID b_j. -> ([B, Na], [B, Na])."""
    d = torch.cdist(a, b).masked_fill(~valid_b.unsqueeze(1), float("inf"))
    return d.min(dim=-1)


# ----------------------------------------------------------------------------- L_cd (7-8)
def density_mask(p: torch.Tensor, valid: torch.Tensor, radius: float, delta: int) -> torch.Tensor:
    """I(rho > delta): rho = valid points of the same cloud within radius (incl. itself)."""
    inside = (torch.cdist(p, p) <= radius) & valid.unsqueeze(1)
    return inside.sum(-1) > delta


def cluster_weighted_mean(
    d: torch.Tensor, cid: torch.Tensor, valid: torch.Tensor, weighting: bool = True
) -> torch.Tensor:
    """Eq. 8 per item. weighting: sum n_c(i) d_i / sum n_c(i) (intent); else plain mean (print)."""
    v = valid.float()
    if not weighting:
        return (d * v).sum(-1) / v.sum(-1).clamp_min(1)
    n_cl = int(cid.max()) + 1
    n_c = torch.zeros(cid.shape[0], n_cl, device=d.device).scatter_add_(1, cid, v)
    w = n_c.gather(1, cid) * v  # [B, N] size of each point's cluster (valid points)
    return (w * d).sum(-1) / w.sum(-1).clamp_min(1)


def l_cd(p_hat, p_tgt, c_src, c_tgt, v_src, v_tgt, hp: LossHyperparams) -> torch.Tensor:
    r, dl = hp.rho_radius, hp.delta
    d_st, _ = nn_dist(p_hat, p_tgt, v_tgt)
    d_st = density_mask(p_hat, v_src, r, dl) * F.relu(d_st - hp.eps)  # Eq. 7
    d_ts, _ = nn_dist(p_tgt, p_hat, v_src)
    d_ts = density_mask(p_tgt, v_tgt, r, dl) * F.relu(d_ts - hp.eps)
    return cluster_weighted_mean(d_st, c_src, v_src, hp.cluster_weighting) + cluster_weighted_mean(
        d_ts, c_tgt, v_tgt, hp.cluster_weighting
    )  # [B]


# ----------------------------------------------------------------------------- L_co (9-11)
def polar_occupancy(xy: torch.Tensor, valid: torch.Tensor, hp: LossHyperparams, soft: bool):
    """Eqs. 9-10 -> S [B, N_r, N_s]. soft: bilinear tent weights + probabilistic OR."""
    theta = 90.0 + torch.atan2(xy[..., 1], xy[..., 0]) * 180.0 / math.pi  # Eq. 9
    r = torch.sqrt((xy * xy).sum(-1) + 1e-12)
    dth, dr = 360.0 / hp.n_theta, hp.r_max / hp.n_r
    inr = valid & (r < hp.r_max)
    b = xy.shape[0]
    if not soft:
        k = (r / dr).floor().long().clamp(0, hp.n_r - 1)
        l = (theta / dth).floor().long() % hp.n_theta  # noqa: E741
        S = torch.zeros(b, hp.n_r * hp.n_theta, device=xy.device)
        S.scatter_add_(1, k * hp.n_theta + l, inr.float())
        return (S > 0).float().view(b, hp.n_r, hp.n_theta)
    # cell-centre coordinates: point at a cell centre -> one-hot weights (= Eq. 10)
    u, v = r / dr - 0.5, theta / dth - 0.5
    k0, l0 = u.floor(), v.floor()
    fu, fv = u - k0, v - l0
    log_empty = torch.zeros(b, hp.n_r * hp.n_theta, device=xy.device)
    for dk, wk in ((0, 1 - fu), (1, fu)):
        for dl_, wl in ((0, 1 - fv), (1, fv)):
            k = k0.long() + dk
            l = (l0.long() + dl_) % hp.n_theta  # noqa: E741  sector wraps at 360 deg
            a = (wk * wl).clamp(0, 1) * (inr & (k >= 0) & (k < hp.n_r)).float()
            idx = k.clamp(0, hp.n_r - 1) * hp.n_theta + l
            log_empty = log_empty.scatter_add(1, idx, torch.log1p(-a.clamp(max=1 - 1e-6)))
    return (1 - torch.exp(log_empty)).view(b, hp.n_r, hp.n_theta)


def l_co(p_hat, p_tgt, v_src, v_tgt, hp: LossHyperparams) -> torch.Tensor:
    Ss = polar_occupancy(p_hat[..., :2], v_src, hp, hp.soft_occupancy)
    St = polar_occupancy(p_tgt[..., :2], v_tgt, hp, hp.soft_occupancy)
    with torch.no_grad():  # L: columns non-empty in BOTH frames (hard occupancy, AND rule)
        Hs = polar_occupancy(p_hat[..., :2], v_src, hp, soft=False)
        Ht = polar_occupancy(p_tgt[..., :2], v_tgt, hp, soft=False)
        cols = (Hs.sum(1) > 0) & (Ht.sum(1) > 0)  # [B, N_s]
    cos = (Ss * St).sum(1) / (Ss.norm(dim=1) * St.norm(dim=1)).clamp_min(1e-8)
    n = cols.sum(-1)
    sim = (cos * cols).sum(-1) / n.clamp_min(1)
    return torch.where(n > 0, 1 - sim, torch.zeros_like(sim))  # [B]


# ----------------------------------------------------------------------------- L_tg / L_ga
def weighted_kabsch(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor):
    """argmin_{R,t} sum_i w_i ||R a_i + t - b_i||^2 (Umeyama without scale). -> R [B,3,3], t [B,3]."""
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    ca, cb = (w.unsqueeze(-1) * a).sum(1), (w.unsqueeze(-1) * b).sum(1)
    H = ((a - ca.unsqueeze(1)) * w.unsqueeze(-1)).transpose(1, 2) @ (b - cb.unsqueeze(1))
    eye = torch.eye(3, device=a.device, dtype=a.dtype)
    H = torch.where((torch.linalg.det(H).abs() < 1e-8)[:, None, None], H + 1e-6 * eye, H)
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
    return R, cb - (R @ ca.unsqueeze(-1)).squeeze(-1)


def silverman_sigma(p: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Silverman's rule (d = 3) on the valid points: (4/(d+2))^(1/(d+4)) n^(-1/(d+4)) mean std."""
    v = valid.float().unsqueeze(-1)
    n = v.sum(1).clamp_min(2)
    mu = (p * v).sum(1) / n
    std = torch.sqrt(((p - mu.unsqueeze(1)) ** 2 * v).sum(1) / (n - 1)).mean(-1)
    return (0.8 ** (1 / 7)) * n.squeeze(-1) ** (-1 / 7) * std.clamp_min(1e-3)


def cs_divergence(a, b, va, vb, sigma: torch.Tensor) -> torch.Tensor:
    """Cauchy-Schwarz divergence of uniform isotropic per-point GMMs with bandwidth sigma [B]:
    g = -log sum_ij N(a_i|b_j,2s^2) + 1/2 log sum_ij N(a_i|a_j,2s^2) + 1/2 log sum_ij N(b_i|b_j,2s^2)
    (normalising constants cancel). >= 0, = 0 iff the mixtures coincide. -> [B]."""

    def lse(x, y, vx, vy):
        e = -torch.cdist(x, y).pow(2) / (4 * sigma[:, None, None] ** 2)
        e = e.masked_fill(~(vx.unsqueeze(-1) & vy.unsqueeze(1)), float("-inf"))
        return torch.logsumexp(e.flatten(1), -1) - torch.log(
            (vx.sum(-1) * vy.sum(-1)).float().clamp_min(1)
        )

    g = -lse(a, b, va, vb) + 0.5 * lse(a, a, va, va) + 0.5 * lse(b, b, vb, vb)
    return g.clamp_min(0)


def icp_pose(p_src, p_tgt, v_src, v_tgt, w_learn=None, iters: int = 10, R=None, t=None):
    """Iterated distance-weighted Kabsch on nearest-neighbour correspondences (Eqs. 12-13 repeated).
    p_src [B,N,3] is the UNWARPED source; (R, t) the starting pose (identity if None). w_learn
    [B,N] optional learned per-point weights: if given, the LAST iteration is differentiable w.r.t.
    it (earlier iterations are detached, a one-step unrolled approximation). -> (R, t)."""
    from contextlib import nullcontext

    b = p_src.shape[0]
    R = torch.eye(3, device=p_src.device).expand(b, 3, 3).clone() if R is None else R
    t = torch.zeros(b, 3, device=p_src.device) if t is None else t
    p = warp(p_src, R, t)
    for it in range(iters):
        grad = w_learn is not None and it == iters - 1
        with nullcontext() if grad else torch.no_grad():
            d, j = nn_dist(p.detach(), p_tgt, v_tgt)
            d = d.masked_fill(~v_src, 0.0)
            dmax = d.max(-1, keepdim=True).values.clamp_min(1e-6)
            w = (dmax - d) / dmax * v_src.float()  # Eq. 12
            if w_learn is not None:
                w = w * w_learn
            nn_pts = p_tgt.gather(1, j.unsqueeze(-1).expand(-1, -1, 3))
            dR, dt = weighted_kabsch(p, nn_pts, w)  # Eq. 13
            R, t = dR @ R, (dR @ t.unsqueeze(-1)).squeeze(-1) + dt
            p = warp(p, dR, dt)
    return R, t


def teacher(p_hat, p_tgt, v_src, v_tgt, R, t, iters: int = 1):
    """Eqs. 12-13, T_tg = dT * T, starting from the predicted pose. The paper gives no iteration
    count ("a single step" is our reading); iters > 1 re-associates and repeats (ICP style), which
    moves the soft label from one partial step to the converged alignment (Phase 2 finding: a
    one-step label leaves the network at 30% of the true yaw rate, 18% over speed).
    p_hat is the source already warped by (R, t)."""
    with torch.no_grad():
        dR, dt = icp_pose(p_hat, p_tgt, v_src, v_tgt, None, iters)
        return dR @ R, (dR @ t.unsqueeze(-1)).squeeze(-1) + dt


def l_tg_ga(inp: LossInputs, p_hat, v_src, v_tgt, hp: LossHyperparams):
    R_tg, t_tg = teacher(
        p_hat.detach(), inp.p_tgt, v_src, v_tgt, inp.R.detach(), inp.t.detach(), hp.teacher_iters
    )
    sigma = (
        torch.full((p_hat.shape[0],), hp.sigma, device=p_hat.device)
        if hp.sigma is not None
        else silverman_sigma(inp.p_tgt, v_tgt)
    ).detach()
    g_pred = cs_divergence(p_hat, inp.p_tgt, v_src, v_tgt, sigma)
    with torch.no_grad():
        g_tg = cs_divergence(warp(inp.p_src, R_tg, t_tg), inp.p_tgt, v_src, v_tgt, sigma)
        M = g_pred.detach() > g_tg  # Eq. 14
    rot = (matrix_to_euler_zyx(inp.R) - matrix_to_euler_zyx(R_tg)).abs().sum(-1)
    tg = M.float() * (hp.rot_weight * rot + (inp.t - t_tg).abs().sum(-1))  # Eq. 15
    ga = (~M).float() * g_pred
    return tg, ga, M, dict(g_pred=g_pred.detach(), g_tg=g_tg, sigma=sigma)


# ----------------------------------------------------------------------------- L_fc (16-17)
def l_fc(f_src, f_tgt, p_hat, p_tgt, v_src, v_tgt, tau: float) -> torch.Tensor:
    d = torch.cdist(p_hat, p_tgt)
    j_pos = d.masked_fill(~v_tgt.unsqueeze(1), float("inf")).argmin(-1)  # Eq. 16
    j_neg = d.masked_fill(~v_tgt.unsqueeze(1), float("-inf")).argmax(-1)
    g = lambda j: f_tgt.gather(1, j.unsqueeze(-1).expand(-1, -1, f_tgt.shape[-1]))  # noqa: E731
    cs = lambda a, b: F.cosine_similarity(a, b, dim=-1).clamp(-1 + 1e-7, 1 - 1e-7)  # noqa: E731
    logits = torch.stack([cs(f_src, g(j_pos)), cs(f_src, g(j_neg))], -1) / tau
    nll = -torch.log_softmax(logits, -1)[..., 0]  # Eq. 17
    v = v_src.float()
    return (nll * v).sum(-1) / v.sum(-1).clamp_min(1)  # [B]


# ----------------------------------------------------------------------------- L_cm (18-19)
def l_cm(R_seq, t_seq, hp: LossHyperparams) -> torch.Tensor:
    """Relative poses T_{k-L+1..k} -> mean over k of Eq. 19 (needs L >= 3). -> [B]."""
    if R_seq is None or R_seq.shape[1] < 3:
        ref = R_seq if R_seq is not None else torch.zeros(1)
        return torch.zeros(ref.shape[0], device=ref.device)
    e = matrix_to_euler_zyx(R_seq)  # R_k as Euler angles (§III-C5)
    a_R, a_t = e[:, 1:] - e[:, :-1], t_seq[:, 1:] - t_seq[:, :-1]  # Eq. 18
    jR = F.relu((a_R[:, 1:] - a_R[:, :-1]).abs().sum(-1) - hp.eps_R)
    jt = F.relu((a_t[:, 1:] - a_t[:, :-1]).abs().sum(-1) - hp.eps_t)
    return hp.lambda_cm * (jR + jt).mean(-1)  # Eq. 19


# ----------------------------------------------------------------------------- total (Eq. 1)
def compute_losses(
    inp: LossInputs, weights: dict | None = None, hp: LossHyperparams | None = None
) -> LossOutputs:
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    hp = hp or LossHyperparams()
    for k in ("p_src", "p_tgt", "f_src", "f_tgt", "R", "t"):  # fail before SVD / cdist do
        _check(f"input_{k}", getattr(inp, k), inp)
    v_src, v_tgt = _ones_like_mask(inp.p_src, inp.valid_src), _ones_like_mask(
        inp.p_tgt, inp.valid_tgt
    )
    p_hat = warp(inp.p_src, inp.R, inp.t)  # P_hat^s = T(P^s), T maps source into target
    terms = dict(
        cd=l_cd(p_hat, inp.p_tgt, inp.cluster_src, inp.cluster_tgt, v_src, v_tgt, hp),
        co=l_co(p_hat, inp.p_tgt, v_src, v_tgt, hp),
        fc=l_fc(inp.f_src, inp.f_tgt, p_hat, inp.p_tgt, v_src, v_tgt, hp.tau),
        cm=l_cm(inp.R_seq, inp.t_seq, hp),
    )
    terms["tg"], terms["ga"], M, diag = l_tg_ga(inp, p_hat, v_src, v_tgt, hp)
    terms = {k: _check(f"L_{k}", v.mean(), inp) for k, v in terms.items()}  # batch mean
    total = _check("L_total", sum(weights[k] * v for k, v in terms.items()), inp)
    return LossOutputs(total=total, tg_mask=M, diag=diag, **terms)
