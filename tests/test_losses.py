"""Tests for core/radar/losses.py (docs/design/losses.md, ADR 0009)."""

import math

import pytest

torch = pytest.importorskip("torch")

from core.radar import losses as L  # noqa: E402
from core.radar.ego_motion import quat_to_matrix  # noqa: E402

HP = L.LossHyperparams()


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _cloud(b=2, n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    # clustered scene: 8 blobs of 25 points within 40 m, flat-ish
    cen = torch.rand(b, 8, 3, generator=g) * torch.tensor([40.0, 40.0, 2.0]) - torch.tensor(
        [20.0, 20.0, 1.0]
    )
    cid = torch.arange(n).remainder(8).expand(b, n)
    p = cen.gather(1, cid.unsqueeze(-1).expand(-1, -1, 3)) + 0.7 * torch.randn(b, n, 3, generator=g)
    return p, cid.clone()


def _inputs(p_src, p_tgt, cs, ct, R=None, t=None, f_src=None, f_tgt=None, **kw):
    b, n, _ = p_src.shape
    R = torch.eye(3).expand(b, 3, 3).clone() if R is None else R
    t = torch.zeros(b, 3) if t is None else t
    f_src = torch.randn(b, n, 16) if f_src is None else f_src
    f_tgt = torch.randn(b, n, 16) if f_tgt is None else f_tgt
    return L.LossInputs(p_src, p_tgt, cs, ct, f_src, f_tgt, R, t, **kw)


# ---------------------------------------------------------------- L_cd
def test_lcd_zero_on_identical_clouds():
    p, c = _cloud()
    v = torch.ones(p.shape[:2], dtype=torch.bool)
    assert torch.allclose(L.l_cd(p, p, c, c, v, v, HP), torch.zeros(2))


def test_lcd_translation_invariant_and_positive_when_misaligned():
    p, c = _cloud(seed=1)
    v = torch.ones(p.shape[:2], dtype=torch.bool)
    q = p + torch.tensor([0.0, 1.5, 0.0])
    a = L.l_cd(p, q, c, c, v, v, HP)
    s = torch.tensor([7.0, -3.0, 0.5])
    assert torch.allclose(a, L.l_cd(p + s, q + s, c, c, v, v, HP), atol=1e-5)
    assert (a > 0.3).all()


def test_eq8_intent_vs_print():
    d = torch.tensor([[1.0, 1.0, 1.0, 4.0]])  # cluster 0 has 3 points (d=1), cluster 1 has 1 (d=4)
    cid = torch.tensor([[0, 0, 0, 1]])
    v = torch.ones(1, 4, dtype=torch.bool)
    assert torch.isclose(L.cluster_weighted_mean(d, cid, v, False), torch.tensor(7 / 4))  # print
    # intent: sum n_c(i) d_i / sum n_c(i) = (3*3*1 + 1*4) / (3*3 + 1) = 13/10
    assert torch.isclose(L.cluster_weighted_mean(d, cid, v, True), torch.tensor(1.3))


def test_density_mask_is_dbscan_core_test():
    p = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [50, 0, 0]]])
    v = torch.ones(1, 5, dtype=torch.bool)
    m = L.density_mask(p, v, radius=3.0, delta=3)  # 4 points within 3 m (> 3); outlier alone
    assert m.tolist() == [[True, True, True, True, False]]


def test_padding_duplicates_excluded():
    p, c = _cloud(b=1, n=100, seed=2)
    v = torch.ones(1, 100, dtype=torch.bool)
    pad = torch.cat([p, p[:, :1].expand(-1, 50, -1) + 30.0], 1)  # far-off padded junk
    cp = torch.cat([c, c[:, :1].expand(-1, 50)], 1)
    vp = torch.cat([v, torch.zeros(1, 50, dtype=torch.bool)], 1)
    q = p + 0.4
    qp = torch.cat([q, q[:, :1].expand(-1, 50, -1)], 1)
    assert torch.allclose(
        L.l_cd(p, q, c, c, v, v, HP), L.l_cd(pad, qp, cp, cp, vp, vp, HP), atol=1e-6
    )


# ---------------------------------------------------------------- L_co
def test_lco_zero_on_identical_and_jumps_on_90deg():
    p, _ = _cloud(seed=3)
    v = torch.ones(p.shape[:2], dtype=torch.bool)
    assert torch.allclose(L.l_co(p, p, v, v, HP), torch.zeros(2), atol=1e-6)
    q = p @ _rz(math.pi / 2).T
    assert (L.l_co(p, q, v, v, HP) > 0.3).all()


def test_soft_occupancy_equals_eq10_at_cell_centres():
    hp = HP
    dth, dr = 360.0 / hp.n_theta, hp.r_max / hp.n_r
    k = torch.tensor([3, 10, 10, 40])
    l = torch.tensor([0, 5, 17, 35])  # noqa: E741
    r, th = (k + 0.5) * dr, (l + 0.5) * dth
    ang = torch.deg2rad(th - 90.0)
    xy = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], -1).unsqueeze(0)
    v = torch.ones(1, 4, dtype=torch.bool)
    soft = L.polar_occupancy(xy, v, hp, soft=True)
    hard = L.polar_occupancy(xy, v, hp, soft=False)
    assert torch.allclose(soft, hard, atol=1e-4) and hard.sum() == 4
    assert all(hard[0, int(a), int(b)] == 1 for a, b in zip(k, l))


def test_soft_lco_has_gradient_hard_does_not():
    p, _ = _cloud(b=1, seed=4)
    v = torch.ones(p.shape[:2], dtype=torch.bool)
    tgt = p @ _rz(math.radians(3)).T
    for soft in (True, False):
        yaw = torch.zeros((), requires_grad=True)
        c, s = torch.cos(yaw), torch.sin(yaw)
        R = torch.stack([torch.stack([c, -s, 0 * c]), torch.stack([s, c, 0 * c]),
                         torch.tensor([0.0, 0.0, 1.0])])  # fmt: skip
        hp = L.LossHyperparams(soft_occupancy=soft)
        out = L.l_co(p @ R.T, tgt, v, v, hp).sum()
        if soft:
            out.backward()
            assert yaw.grad is not None and yaw.grad.abs() > 0  # moves toward alignment
            assert yaw.grad < 0  # increasing yaw toward +3 deg lowers the loss
        else:
            assert not out.requires_grad  # Eq. 10 occupancy: no gradient path to the pose


# ---------------------------------------------------------------- L_tg / L_ga
def test_weighted_kabsch_recovers_known_transform():
    p, _ = _cloud(b=2, seed=5)
    R = quat_to_matrix(torch.tensor([[0.9, 0.1, -0.2, 0.3], [1.0, 0.0, 0.0, 0.05]]))
    t = torch.tensor([[1.0, -2.0, 0.5], [0.3, 0.0, 0.0]])
    q = L.warp(p, R, t)
    Rk, tk = L.weighted_kabsch(p, q, torch.rand(2, p.shape[1]) + 0.1)
    assert torch.allclose(Rk, R, atol=1e-4) and torch.allclose(tk, t, atol=1e-3)
    assert torch.allclose(torch.linalg.det(Rk), torch.ones(2), atol=1e-5)


def test_cs_divergence_closed_form_matches_numeric_integration():
    a = torch.tensor([[[0.0, 0, 0], [1.0, 0.5, 0]]])
    b = torch.tensor([[[0.4, 0, 0.2], [1.5, 1.0, 0]]])
    v = torch.ones(1, 2, dtype=torch.bool)
    s = 0.5
    g = L.cs_divergence(a, b, v, v, torch.tensor([s]))
    ax = torch.linspace(-3, 4.5, 121, dtype=torch.float64)
    X = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)

    def pdf(c):
        return torch.exp(-((X[:, None] - c.double()[None]) ** 2).sum(-1) / (2 * s * s)).mean(1)

    pa, pb = pdf(a[0]), pdf(b[0])
    num = -torch.log((pa * pb).sum() / torch.sqrt((pa * pa).sum() * (pb * pb).sum()))
    assert abs(float(g) - float(num)) < 1e-4


def test_cs_divergence_zero_self_symmetric_monotone():
    p, _ = _cloud(b=1, seed=6)
    v = torch.ones(p.shape[:2], dtype=torch.bool)
    s = torch.tensor([0.8])
    assert float(L.cs_divergence(p, p, v, v, s)) < 1e-5
    q1, q2 = p + torch.tensor([0.5, 0, 0]), p + torch.tensor([2.0, 0, 0])
    g1, g2 = L.cs_divergence(p, q1, v, v, s), L.cs_divergence(p, q2, v, v, s)
    assert torch.allclose(g1, L.cs_divergence(q1, p, v, v, s), atol=1e-5) and g2 > g1 > 0


def _misaligned(R_err, t_err, seed=7):
    p, c = _cloud(b=1, n=300, seed=seed)
    R_true, t_true = _rz(math.radians(4)).unsqueeze(0), torch.tensor([[1.0, 0.2, 0.0]])
    q = L.warp(p, R_true, t_true)
    R = R_err @ R_true
    t = t_true + t_err
    return _inputs(p, q, c, c, R=R, t=t)


def test_tg_mask_fires_on_good_refinement():
    inp = _misaligned(_rz(math.radians(1.5)).unsqueeze(0), torch.tensor([[0.6, -0.4, 0.0]]))
    out = L.compute_losses(inp)
    assert out.tg_mask.all() and out.tg > 0 and out.ga == 0
    assert out.diag["g_tg"] < out.diag["g_pred"]


def test_tg_mask_off_when_prediction_is_already_exact():
    inp = _misaligned(torch.eye(3).unsqueeze(0), torch.zeros(1, 3))
    out = L.compute_losses(inp)
    # exact prediction: Kabsch cannot lower the divergence -> M = 0, L_ga takes over (and ~0)
    assert not out.tg_mask.any() and out.tg == 0 and out.ga < 1e-3


def test_garbage_teacher_is_rejected_by_selection():
    """Nearest neighbours taken in a decoy cloud (shifted 3 m) give a teacher that is WORSE than
    the exact prediction on the real target: Eq. 14 must not select it (M = 0)."""
    p, _ = _cloud(b=1, n=200, seed=8)
    v = torch.ones(1, 200, dtype=torch.bool)
    R, t = torch.eye(3).unsqueeze(0), torch.zeros(1, 3)
    R_tg, t_tg = L.teacher(p, p + torch.tensor([0.0, 3.0, 0.0]), v, v, R, t)
    s = L.silverman_sigma(p, v)
    g_pred = L.cs_divergence(L.warp(p, R, t), p, v, v, s)
    g_tg = L.cs_divergence(L.warp(p, R_tg, t_tg), p, v, v, s)
    assert g_tg > g_pred  # M = I(g_pred > g_tg) = 0


# ---------------------------------------------------------------- L_fc
def test_lfc_sign():
    p, c = _cloud(b=1, n=100, seed=9)
    v = torch.ones(1, 100, dtype=torch.bool)
    f_t = torch.nn.functional.normalize(torch.randn(1, 100, 16), dim=-1)
    d = torch.cdist(p, p)
    pos, neg = d.argmin(-1), d.argmax(-1)
    g = lambda j: f_t.gather(1, j.unsqueeze(-1).expand(-1, -1, 16))  # noqa: E731
    good = L.l_fc(g(pos) - g(neg), f_t, p, p, v, v, 0.1)
    bad = L.l_fc(g(neg) - g(pos), f_t, p, p, v, v, 0.1)
    assert good < 0.05 and bad > 5.0


# ---------------------------------------------------------------- L_cm
def test_lcm_zero_constant_velocity_positive_on_jerk():
    b, n = 1, 5
    R = _rz(math.radians(2)).expand(b, n, 3, 3).clone()
    t = torch.tensor([1.0, 0.0, 0.0]).expand(b, n, 3).clone()
    assert torch.allclose(L.l_cm(R, t, HP), torch.zeros(b))
    t2 = t.clone()
    t2[:, 3] = torch.tensor([2.5, 0.0, 0.0])  # sudden speed change
    R2 = R.clone()
    R2[:, 2] = _rz(math.radians(12))
    assert (L.l_cm(R2, t, HP) > 0).all() and (L.l_cm(R, t2, HP) > 0).all()
    small = t.clone()
    small[:, 3] = torch.tensor([1.1, 0.0, 0.0])  # inside the dead zone
    assert torch.allclose(L.l_cm(R, small, HP), torch.zeros(b))
    assert torch.allclose(L.l_cm(R[:, :2], t[:, :2], HP), torch.zeros(b))  # L < 3


# ---------------------------------------------------------------- whole objective
def test_gradient_flow_to_pose_and_features():
    p, c = _cloud(b=2, seed=10)
    q = L.warp(p, _rz(0.05).expand(2, 3, 3), torch.tensor([[0.8, 0.1, 0.0]] * 2))
    t = torch.zeros(2, 3, requires_grad=True)
    yaw = torch.zeros(2, requires_grad=True)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(yaw), torch.ones_like(yaw)
    R = torch.stack([torch.stack([cy, -sy, z], -1), torch.stack([sy, cy, z], -1),
                     torch.stack([z, z, o], -1)], -2)  # fmt: skip
    f_s = torch.randn(2, p.shape[1], 16, requires_grad=True)
    inp = _inputs(p, q, c, c, R=R, t=t, f_src=f_s)
    out = L.compute_losses(inp)
    for name in ("cd", "co", "fc"):
        gt, gy = torch.autograd.grad(
            getattr(out, name), (t, yaw), retain_graph=True, allow_unused=True
        )
        assert (gt is not None and gt.abs().sum() > 0) or name == "fc", name
    gf = torch.autograd.grad(out.fc, f_s, retain_graph=True)[0]
    assert gf.abs().sum() > 0
    out.total.backward()
    assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
    assert torch.isfinite(yaw.grad).all() and yaw.grad.abs().sum() > 0


def test_no_nan_on_pathological_inputs():
    b, n = 1, 64
    zeros = torch.zeros(b, n, 3)  # all points at the origin, one cluster
    c = torch.zeros(b, n, dtype=torch.long)
    out = L.compute_losses(_inputs(zeros, zeros, c, c))
    assert all(torch.isfinite(getattr(out, k)) for k in ("total", "cd", "co", "tg", "ga", "fc"))
    line = torch.zeros(b, n, 3)
    line[..., 0] = torch.linspace(0, 10, n)  # collinear: degenerate SVD
    out = L.compute_losses(_inputs(line, line + 0.3, c, c))
    assert torch.isfinite(out.total)


def test_nan_crashes_loudly(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "CRASH_DIR", tmp_path)
    p, c = _cloud(b=1, seed=11)
    p[0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        L.compute_losses(_inputs(p, p.clone(), c, c))
    assert list(tmp_path.iterdir())


def test_iterated_teacher_converges_further_than_single_step():
    """Rotation about a point far from the origin + 2 m shift: one Kabsch step on nearest-neighbour
    correspondences is partial; iterating approaches the true transform (ICP)."""
    p, _ = _cloud(b=1, n=300, seed=12)
    v = torch.ones(1, 300, dtype=torch.bool)
    R_true, t_true = _rz(math.radians(6)).unsqueeze(0), torch.tensor([[2.0, -1.0, 0.0]])
    q = L.warp(p, R_true, t_true)
    R0, t0 = torch.eye(3).unsqueeze(0), torch.zeros(1, 3)

    def err(it):
        R1, t1 = L.teacher(L.warp(p, R0, t0), q, v, v, R0, t0, iters=it)
        return float((t1 - t_true).norm()) + float((R1 - R_true).abs().sum())

    assert err(1) > err(10) and err(10) < 0.3 * err(1)
    assert L.teacher(p, q, v, v, R0, t0, iters=1)[1].shape == (1, 3)


def test_rot_weight_scales_only_the_rotation_term_of_ltg():
    inp = _misaligned(_rz(math.radians(1.5)).unsqueeze(0), torch.tensor([[0.6, -0.4, 0.0]]))
    a = L.compute_losses(inp, hp=L.LossHyperparams(rot_weight=1.0))
    b = L.compute_losses(inp, hp=L.LossHyperparams(rot_weight=57.2958))
    assert a.tg_mask.all() and b.tg_mask.all() and b.tg > a.tg
    # tg = rot_weight * rot + trans, linear in the weight
    c = L.compute_losses(inp, hp=L.LossHyperparams(rot_weight=2 * 57.2958))
    assert torch.isclose((c.tg - b.tg), (b.tg - a.tg) * 57.2958 / 56.2958, rtol=1e-3)
