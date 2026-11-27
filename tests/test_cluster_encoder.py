"""Tests for core/radar/cluster_encoder.py (docs/design/cluster_encoder.md, ADR 0009)."""

import pytest

torch = pytest.importorskip("torch")

from core.radar.cluster_encoder import (  # noqa: E402
    ClusterAwareEncoder,
    ball_query,
    pool_per_cluster,
)
from core.radar.preprocess import BatchedPreprocessedFrame  # noqa: E402


def _frame(b, n, n_clusters, seed):
    g = torch.Generator().manual_seed(seed)
    pts = torch.cat(
        [torch.rand(b, n, 3, generator=g) * 40 - 20, torch.randn(b, n, 2, generator=g)], -1
    )
    pts[..., 2] *= 0.1
    cid = torch.stack([torch.randint(0, int(L), (n,), generator=g) for L in n_clusters])
    cid[:, : max(n_clusters)] = torch.stack(
        [torch.arange(max(n_clusters)) % int(L) for L in n_clusters]
    )  # every cluster id < L present
    return BatchedPreprocessedFrame(
        points=pts,
        cluster_ids=cid,
        n_clusters=torch.tensor(n_clusters),
        source_indices=torch.arange(n).expand(b, n),
        is_duplicate=torch.zeros(b, n, dtype=torch.bool),
    )


@pytest.fixture(scope="module")
def enc():
    torch.manual_seed(42)
    return ClusterAwareEncoder().eval()


def test_shapes(enc):
    src, tgt = _frame(2, 128, [3, 7], 0), _frame(2, 128, [5, 4], 1)
    with torch.no_grad():
        o = enc(src, tgt)
    assert o.f_src.shape == o.f_tgt.shape == o.h_src.shape == o.motion.shape == (2, 128, 256)
    assert o.cluster_feat_src.shape == (2, 7, 256) and o.cluster_cent_tgt.shape == (2, 7, 3)
    assert o.cluster_mask_src.tolist() == [[True] * 3 + [False] * 4, [True] * 7]
    assert all(torch.isfinite(t).all() for t in (o.f_src, o.h_src, o.motion))


def test_weight_sharing_identical_inputs_identical_features(enc):
    src = _frame(1, 64, [3], 0)
    with torch.no_grad():
        o = enc(src, src)
    assert isinstance(enc.point_feat, torch.nn.Module)
    assert torch.equal(o.f_src, o.f_tgt) and torch.equal(o.h_src, o.h_tgt)


def test_eq2_cluster_pool_matches_hand_computation():
    f = torch.tensor([[[1.0, 0], [3.0, 2], [10.0, 10], [0.0, 4]]])
    xyz = torch.tensor([[[0.0, 0, 0], [2, 0, 0], [5, 5, 5], [0, 2, 0]]])
    cid = torch.tensor([[0, 0, 1, 0]])
    fc, xc, m = pool_per_cluster(f, xyz, cid, l_max=3)
    assert torch.allclose(fc[0, 0], torch.tensor([4 / 3, 2.0])) and torch.allclose(
        fc[0, 1], torch.tensor([10.0, 10])
    )
    assert torch.allclose(xc[0, 0], torch.tensor([2 / 3, 2 / 3, 0])) and m.tolist() == [
        [True, True, False]
    ]
    assert torch.equal(fc[0, 2], torch.zeros(2))


def test_eq3_every_point_gets_its_cluster_feature(enc):
    src = _frame(1, 64, [4], 3)
    with torch.no_grad():
        o = enc(src, src)
    cid = src.cluster_ids[0]
    for c in range(4):
        rows = o.h_src[0, cid == c]
        assert torch.allclose(rows, rows[:1].expand_as(rows))
    assert not torch.allclose(o.h_src[0, cid == 0][0], o.h_src[0, cid == 1][0])


def test_cost_volume_invariant_to_target_order(enc):
    """With target features fixed, re-ordering target points must not change M (weighted sums
    are order-free). The set-conv ball query itself is order-dependent when more than nsample
    points fall in the radius (pointnet2 semantics, as upstream), so it is held fixed here."""
    g = torch.Generator().manual_seed(7)
    xs, xt = torch.rand(1, 96, 3, generator=g) * 20, torch.rand(1, 96, 3, generator=g) * 20
    fs, ft, hs, ht = (torch.randn(1, 96, 256, generator=g) for _ in range(4))
    perm = torch.randperm(96, generator=g)
    with torch.no_grad():
        a = enc.cost(xs, xt, fs, ft, hs, ht)
        b = enc.cost(xs, xt[:, perm], fs, ft[:, perm], hs, ht[:, perm])
    assert torch.allclose(a, b, atol=1e-5)


def test_gradient_reaches_every_parameter():
    torch.manual_seed(0)
    e = ClusterAwareEncoder().train()
    o = e(_frame(2, 64, [3, 5], 0), _frame(2, 64, [4, 2], 1))
    (o.motion.sum() + o.f_src.sum()).backward()
    missing = [
        n for n, p in e.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
    ]
    assert not missing, missing


def test_padded_clusters_do_not_influence_points(enc):
    src = _frame(1, 64, [3], 5)
    with torch.no_grad():
        a = enc(src, src)
        big = _frame(1, 64, [7], 6)  # forces L_max = 7 for the batch below
        both = BatchedPreprocessedFrame(
            torch.cat([src.points, big.points]),
            torch.cat([src.cluster_ids, big.cluster_ids]),
            torch.tensor([3, 7]),
            torch.cat([src.source_indices, big.source_indices]),
            torch.cat([src.is_duplicate, big.is_duplicate]),
        )
        b = enc(both, both)
    assert torch.allclose(a.h_src[0], b.h_src[0], atol=1e-5) and torch.allclose(
        a.motion[0], b.motion[0], atol=1e-5
    )
    assert torch.equal(b.cluster_feat_src[0, 3:], torch.zeros(4, 256))


def test_ball_query_pointnet2_semantics():
    xyz = torch.tensor([[[0.0, 0, 0], [5, 0, 0], [1, 0, 0], [0.5, 0, 0]]])
    idx = ball_query(xyz, xyz[:, :1], radius=1.2, nsample=4)
    assert idx.tolist() == [[[0, 2, 3, 0]]]  # in index order, padded with the first hit


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU memory check")
def test_memory_paper_batch_on_gpu():
    torch.cuda.reset_peak_memory_stats()
    e = ClusterAwareEncoder().cuda().train()
    s, t = _frame(24, 256, [20] * 24, 0), _frame(24, 256, [20] * 24, 1)

    def mv(f):
        fields = (f.points, f.cluster_ids, f.n_clusters, f.source_indices, f.is_duplicate)
        return BatchedPreprocessedFrame(*(x.cuda() for x in fields))

    o = e(mv(s), mv(t))
    o.motion.sum().backward()
    assert torch.cuda.max_memory_allocated() < 8 * 2**30


def test_pos_feat_adds_absolute_position_to_point_features_only():
    """Per-point features f are shift-invariant by default (relative offsets + RRV/RCS); pos_feat
    (our option) appends x / 50 m. (The motion feature is position-dependent either way: Eq. 3's
    cluster feature carries the absolute cluster centroid.)"""
    torch.manual_seed(7)
    plain, posf = ClusterAwareEncoder().eval(), ClusterAwareEncoder(pos_feat=True).eval()
    src, tgt = _frame(1, 64, [3], 0), _frame(1, 64, [3], 1)
    shifted_s, shifted_t = _frame(1, 64, [3], 0), _frame(1, 64, [3], 1)
    for fr in (shifted_s, shifted_t):
        fr.points[..., :3] += torch.tensor([30.0, -10.0, 0.0])
    with torch.no_grad():
        a, b = plain(src, tgt), plain(shifted_s, shifted_t)
        c, d = posf(src, tgt), posf(shifted_s, shifted_t)
    assert torch.allclose(a.f_src, b.f_src, atol=1e-5)
    assert not torch.allclose(c.f_src, d.f_src, atol=1e-3)
    assert not torch.allclose(a.motion, b.motion, atol=1e-3)  # via Eq. 3 cluster centroids
    assert c.motion.shape == a.motion.shape == (1, 64, 256)
