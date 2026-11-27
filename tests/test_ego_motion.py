"""Tests for core/radar/ego_motion.py (docs/design/ego_motion.md, ADR 0009)."""

import math

import pytest

torch = pytest.importorskip("torch")

from core.radar.ego_motion import (  # noqa: E402
    EgoMotionDecoder,
    assert_se3,
    quat_to_matrix,
)


def _inputs(b, n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, n, d, generator=g), torch.randn(b, n, d, generator=g)


@pytest.fixture(scope="module")
def dec():
    torch.manual_seed(0)
    return EgoMotionDecoder(feature_dim=64)


def test_shapes(dec):
    f, m = _inputs(2, 512, 64)
    o = dec(f, m)
    assert o.R.shape == (2, 3, 3) and o.t.shape == (2, 3) and o.T.shape == (2, 4, 4)
    assert o.q.shape == (2, 4) and o.weights.shape == (2, 512) and o.hidden.shape == (2, 128)
    assert o.sigma is None  # uncertainty head off by default (ADR 0009)
    assert all(x.dtype == torch.float32 for x in (o.R, o.t, o.T, o.weights, o.hidden))


def test_default_dims_match_encoder():
    dec = EgoMotionDecoder()
    assert dec.feature_dim == 256 and dec.rot_head[0].in_features == 512  # upstream mp_q 512
    with pytest.raises(ValueError):
        dec(*_inputs(1, 8, 64))


def test_softmax_weights_sum_to_one(dec):
    o = dec(*_inputs(3, 100, 64, seed=1))
    assert torch.allclose(o.weights.sum(-1), torch.ones(3), atol=1e-5)
    assert (o.weights > 0).all()


def test_se3_invariants_random_inputs(dec):
    for s in range(100):
        assert_se3(dec(*_inputs(2, 32, 64, seed=s)).T)


def test_quat_to_matrix_known_rotations():
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)  # 90 deg about z: q = (cos45, 0, 0, sin45)
    R = quat_to_matrix(torch.tensor([[1.0, 0, 0, 0], [c, 0, 0, s]]))
    assert torch.allclose(R[0], torch.eye(3), atol=1e-6)
    assert torch.allclose(R[1], torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), atol=1e-6)
    # sign invariance q ~ -q, and scale invariance (s = 2 / |q|^2)
    q = torch.randn(5, 4)
    assert torch.allclose(quat_to_matrix(q), quat_to_matrix(-3.0 * q), atol=1e-5)


def test_identity_init_gives_identity_pose_for_any_input():
    torch.manual_seed(1)
    dec = EgoMotionDecoder(feature_dim=64, init_identity=True)
    o = dec(*_inputs(4, 50, 64, seed=2))
    assert torch.allclose(o.R, torch.eye(3).expand(4, 3, 3), atol=1e-6)
    assert torch.allclose(o.t, torch.zeros(4, 3), atol=1e-6)


def test_gru_state_propagates(dec):
    f, m = _inputs(2, 40, 64, seed=3)
    o1 = dec(f, m)
    o2 = dec(f, m, o1.hidden)
    assert not torch.allclose(o1.hidden, o2.hidden)
    assert not torch.allclose(o1.t, o2.t)  # same frame, different history -> different pose
    assert torch.allclose(dec(f, m, dec.reset_hidden(2)).t, o1.t)  # None == zeros


def test_reset_hidden(dec):
    h = dec.reset_hidden(3)
    assert h.shape == (3, 128) and (h == 0).all()


def test_weights_follow_eq5_inputs_not_m_hat(dec):
    """Eq. 5 uses F ⊕ M: the GRU history must not change W."""
    f, m = _inputs(2, 30, 64, seed=4)
    o1 = dec(f, m)
    o2 = dec(f, m, torch.randn(2, 128))
    assert torch.allclose(o1.weights, o2.weights)


def test_permutation_invariance_over_points(dec):
    f, m = _inputs(2, 60, 64, seed=5)
    p = torch.randperm(60)
    o1, o2 = dec(f, m), dec(f[:, p], m[:, p])
    assert torch.allclose(o1.T, o2.T, atol=1e-5)
    assert torch.allclose(o1.weights[:, p], o2.weights, atol=1e-6)


def test_gradient_flow_every_parameter():
    torch.manual_seed(2)
    dec = EgoMotionDecoder(feature_dim=64, uncertainty=True)
    f, m = _inputs(2, 20, 64, seed=6)
    f.requires_grad_(True)
    m.requires_grad_(True)
    o = dec(f, m, dec(f, m).hidden)  # 2-step unroll: weight_hh multiplies a zero state at step 1
    (o.t.norm() + o.R.sum() + o.sigma.sum()).backward()
    for name, p in dec.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    assert f.grad.abs().sum() > 0 and m.grad.abs().sum() > 0


def test_uncertainty_head_logvar_ready():
    torch.manual_seed(3)
    dec = EgoMotionDecoder(feature_dim=64, uncertainty=True)
    s = dec(*_inputs(2, 20, 64, seed=7)).sigma
    assert s.shape == (2, 6) and torch.isfinite(s.exp()).all() and (s.exp() > 0).all()


def test_end_to_end_with_encoder():
    from core.radar.cluster_encoder import ClusterAwareEncoder
    from tests.test_cluster_encoder import _frame

    torch.manual_seed(4)
    enc, dec = ClusterAwareEncoder().eval(), EgoMotionDecoder().eval()
    src, tgt = _frame(2, 128, [3, 5], 0), _frame(2, 128, [4, 4], 1)
    with torch.no_grad():
        e = enc(src, tgt)
        o = dec(e.f_src, e.motion)
    assert_se3(o.T)
    assert o.weights.shape == (2, 128)


def test_scaled_rotvec_parameterisation_is_exact_and_starts_at_identity():
    from scipy.spatial.transform import Rotation

    torch.manual_seed(5)
    dec = EgoMotionDecoder(feature_dim=64, rot_scale=0.01, trans_scale=0.5, init_identity=True)
    f, m = _inputs(3, 40, 64, seed=8)
    o = dec(f, m)
    assert torch.allclose(o.R, torch.eye(3).expand(3, 3, 3), atol=1e-6) and (o.t == 0).all()
    assert_se3(o.T)
    # head output of 1.0 means a rotation of rot_scale rad about that axis; t in units of trans_scale
    with torch.no_grad():
        dec.rot_head[-1].bias.copy_(torch.tensor([0.0, 0.0, 1.0]))
        dec.trans_head[-1].bias.copy_(torch.tensor([1.0, 0.0, -2.0]))
    o = dec(f, m)
    want = Rotation.from_rotvec([0, 0, 0.01]).as_matrix()
    assert torch.allclose(o.R[0], torch.tensor(want, dtype=torch.float32), atol=1e-7)
    assert torch.allclose(o.t[0], torch.tensor([0.5, 0.0, -1.0]), atol=1e-6)
    assert_se3(o.T)


class _FixedFlow(torch.nn.Module):
    """Stand-in flow head returning the exact rigid flow of a known (R, t)."""

    def __init__(self, xyz, R, t):
        super().__init__()
        self.flow = (xyz @ R.transpose(-1, -2) + t.unsqueeze(1)) - xyz

    def forward(self, x):
        return self.flow


def test_kabsch_head_recovers_rigid_motion_from_exact_flow():
    torch.manual_seed(9)
    dec = EgoMotionDecoder(feature_dim=64, kabsch_head=True, flow_scale=1.0)
    f, m = _inputs(2, 80, 64, seed=10)
    xyz = torch.randn(2, 80, 3) * 20
    R = quat_to_matrix(torch.tensor([[0.99, 0.01, -0.02, 0.05], [1.0, 0.0, 0.0, 0.003]]))
    t = torch.tensor([[0.4, 0.01, 0.0], [-0.3, 0.0, 0.02]])
    dec.flow_head = _FixedFlow(xyz, R, t)
    o = dec(f, m, None, xyz)
    assert torch.allclose(o.R, R, atol=1e-5) and torch.allclose(o.t, t, atol=1e-4)
    assert_se3(o.T) and o.q is None and o.flow.shape == (2, 80, 3)


def test_kabsch_head_identity_at_init_needs_xyz_and_has_finite_gradients():
    torch.manual_seed(11)
    dec = EgoMotionDecoder(feature_dim=64, kabsch_head=True)
    f, m = _inputs(2, 60, 64, seed=12)
    xyz = torch.randn(2, 60, 3) * 15
    xyz[..., 2] *= 0.05  # near-planar cloud: the hard case for SVD gradients
    o = dec(f, m, None, xyz)
    assert torch.allclose(o.R, torch.eye(3).expand(2, 3, 3), atol=1e-5) and o.t.abs().max() < 1e-5
    with pytest.raises(ValueError):
        dec(f, m)
    with torch.no_grad():  # move away from the zero init so every parameter matters
        for p in dec.flow_head.parameters():
            p.add_(0.02 * torch.randn_like(p))
    o = dec(f, m, dec.reset_hidden(2), xyz)
    (o.t.norm() + (o.R - torch.eye(3)).abs().sum()).backward()
    for name, p in dec.named_parameters():
        if name.startswith(("flow_head", "weight_head", "proj_out", "gru", "proj_in")):
            assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_icp_head_starts_as_plain_icp_and_learns_through_weights():
    from core.radar import losses as L

    torch.manual_seed(13)
    dec = EgoMotionDecoder(feature_dim=64, icp_head=True, icp_iters=15)
    f, m = _inputs(2, 150, 64, seed=14)
    g = torch.Generator().manual_seed(15)
    src = torch.rand(2, 150, 3, generator=g) * 40 - 20
    R = quat_to_matrix(torch.tensor([[0.9997, 0.0, 0.0, 0.0262], [1.0, 0.0, 0.0, -0.01]]))
    t = torch.tensor([[0.6, -0.1, 0.0], [0.4, 0.05, 0.0]])
    tgt = L.warp(src, R, t)
    v = torch.ones(2, 150, dtype=torch.bool)
    o = dec(f, m, None, src, tgt, v, v)
    assert torch.allclose(o.weights, torch.full((2, 150), 1 / 150), atol=1e-6)  # uniform at init
    assert torch.allclose(o.R, R, atol=2e-3) and torch.allclose(o.t, t, atol=2e-2)
    ref = L.teacher(src, tgt, v, v, torch.eye(3).expand(2, 3, 3), torch.zeros(2, 3), 15)
    assert torch.allclose(o.R, ref[0], atol=1e-5) and torch.allclose(o.t, ref[1], atol=1e-5)
    assert_se3(o.T)
    with torch.no_grad():  # non-uniform weights: gradient must reach the weight head
        dec.weight_head.weight.add_(0.05 * torch.randn_like(dec.weight_head.weight))
    o = dec(f, m, None, src, tgt + 0.3 * torch.randn_like(tgt), v, v)
    o.t.norm().backward()
    g = dec.weight_head.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    with pytest.raises(ValueError):
        dec(f, m)
