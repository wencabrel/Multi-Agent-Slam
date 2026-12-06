"""core/descriptors/global_pool.py and triplet_loss.py (docs/design/cluster_descriptor.md)."""

import torch

from core.descriptors import ClusterDescriptor, NetVLADPool, triplet_loss, MARGIN


def test_pool_shape_and_unit_norm():
    pool = NetVLADPool().eval()
    d = torch.randn(3, 25, 128)
    mask = torch.ones(3, 25, dtype=torch.bool)
    mask[1, 20:] = False
    y = pool(d, mask)
    assert y.shape == (3, 512)
    assert torch.allclose(y.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_pool_rejects_wrong_in_dim():
    pool = NetVLADPool().eval()
    try:
        pool(torch.randn(2, 10, 64), torch.ones(2, 10, dtype=torch.bool))
        raise AssertionError
    except ValueError:
        pass


def test_pool_mask_removes_contribution():
    """A fully-masked-out scan should give the same output as having only the centroids residual."""
    pool = NetVLADPool().eval()
    d = torch.randn(1, 10, 128)
    mask_on = torch.ones(1, 10, dtype=torch.bool)
    mask_off = torch.zeros(1, 10, dtype=torch.bool)
    y_on = pool(d, mask_on)
    y_off = pool(d, mask_off)
    # With everything masked, assignments are 0 so VLAD residuals aggregate to zero; the pre-proj
    # vector is zero, projection shifts by bias, then L2-normalised.  It must NOT equal y_on.
    assert not torch.allclose(y_on, y_off, atol=1e-4)


def test_triplet_margin_from_guideline():
    assert MARGIN == 0.3


def test_triplet_zero_when_positive_beats_negative_by_margin():
    a = torch.zeros(1, 4)
    p = torch.zeros(1, 4)
    n = torch.full((1, 4), 1.0)  # d_an = 4 > 0 + 0.3
    assert triplet_loss(a, p, n).item() == 0.0


def test_triplet_positive_when_negative_closer():
    a = torch.zeros(1, 4)
    p = torch.full((1, 4), 1.0)  # d_ap = 4
    n = torch.zeros(1, 4)  # d_an = 0  -> 4 - 0 + 0.3 = 4.3
    assert abs(triplet_loss(a, p, n).item() - 4.3) < 1e-6


def test_gradient_flows_end_to_end():
    head = ClusterDescriptor()
    pool = NetVLADPool()
    d = pool(head(torch.randn(3, 20, 256)), torch.ones(3, 20, dtype=torch.bool))
    loss = triplet_loss(d[0:1], d[1:2], d[2:3])
    loss.backward()
    assert pool.proj.weight.grad is not None
    assert head.net[1].weight.grad is not None
