"""Tests for core/radar/preprocess.py (docs/design/preprocess.md, ADR 0009). CPU only."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from core.radar.preprocess import (  # noqa: E402
    InsufficientClustersError,
    InsufficientPointsError,
    farthest_point_order,
    preprocess_batch,
    preprocess_radar_frame,
)


def _blobs(sizes, spacing=20.0, seed=0, z=0.0):
    """Well-separated clusters in XY (radius ~0.5 m), last two columns = rrv, rcs."""
    g = np.random.default_rng(seed)
    pts = []
    for i, n in enumerate(sizes):
        c = np.array([spacing * (i + 1), 0.0])
        xy = c + g.normal(0, 0.3, (n, 2))
        pts.append(np.c_[xy, np.full(n, z), g.normal(0, 1, (n, 2))])
    return torch.tensor(np.concatenate(pts), dtype=torch.float32)


def _gen(seed=42):
    return torch.Generator().manual_seed(seed)


def test_shapes_and_dtypes():
    out = preprocess_radar_frame(_blobs([200, 150, 100]), "vod", 256, _gen())
    assert out.points.shape == (256, 5) and out.points.dtype == torch.float32
    assert out.cluster_ids.shape == (256,) and out.cluster_ids.dtype == torch.int64
    assert out.source_indices.dtype == torch.int64 and out.is_duplicate.dtype == torch.bool
    assert out.n_clusters == 3
    b = preprocess_batch([_blobs([100, 100]), _blobs([80, 90, 70], seed=1)], "vod", 128, _gen())
    assert b.points.shape == (2, 128, 5) and b.n_clusters.tolist() == [2, 3]


def test_height_filter_keeps_inclusive_range():
    base = _blobs([60, 60])
    planted = torch.tensor(
        [[20.0, 0.1, z, 0.0, 0.0] for z in (-5.0, -3.0, -2.0, 0.0, 2.0, 3.0, 5.0)]
    )
    out = preprocess_radar_frame(torch.cat([base, planted]), "vod", 64, _gen())
    zs = set(np.round(out.points[:, 2].numpy(), 3).tolist())
    assert -5.0 not in zs and 5.0 not in zs
    assert all(-3.0 <= z <= 3.0 for z in zs)


def test_dbscan_determinism_and_no_noise_label():
    x = torch.cat([_blobs([100, 80]), torch.tensor([[500.0, 500.0, 0.0, 0.0, 0.0]])])  # isolated
    a = preprocess_radar_frame(x, "vod", 128, _gen())
    b = preprocess_radar_frame(x, "vod", 128, _gen())
    assert torch.equal(a.cluster_ids, b.cluster_ids) and torch.equal(a.points, b.points)
    assert (a.cluster_ids >= 0).all() and int(a.cluster_ids.max()) == a.n_clusters - 1
    assert not (a.points[:, 0] == 500.0).any()  # noise point dropped


def test_ntu_uses_its_own_dbscan_params():
    # blobs 2.5 m apart, sigma 0.08 m (nearest cross-blob gap ~2 m): merged at eps 3 m (vod),
    # separate at eps 1.5 m (ntu); a third blob far away keeps >= 2 clusters in both cases
    g = np.random.default_rng(3)
    xy = np.r_[
        g.normal([0, 0], 0.08, (60, 2)),
        g.normal([2.5, 0], 0.08, (60, 2)),
        g.normal([40, 0], 0.08, (60, 2)),
    ]
    gap = np.linalg.norm(xy[:60, None] - xy[None, 60:120], axis=-1).min()
    assert 1.5 < gap < 3.0, gap
    x = torch.tensor(np.c_[xy, np.zeros((180, 3))], dtype=torch.float32)
    assert preprocess_radar_frame(x, "vod", 64, _gen()).n_clusters == 2
    assert preprocess_radar_frame(x, "ntu4dradlm", 64, _gen()).n_clusters == 3


def test_plain_fps_spreads_points():
    # FPS on a line picks the endpoints early and covers the extent (ADR 0009: plain FPS)
    xyz = torch.stack([torch.linspace(0, 99, 100), torch.zeros(100), torch.zeros(100)], 1)
    idx = farthest_point_order(xyz, 5, _gen(0))
    assert len(set(idx.tolist())) == 5
    picked = sorted(xyz[idx, 0].tolist())
    assert picked[0] == 0.0 and picked[-1] == 99.0


def test_upsample_pads_with_exact_duplicates():
    x = _blobs([100, 100])  # 200 points, all clustered
    out = preprocess_radar_frame(x, "vod", 256, _gen())
    assert out.points.shape == (256, 5)
    assert not out.is_duplicate[:200].any() and out.is_duplicate[200:].all()
    assert torch.equal(out.source_indices[:200], torch.arange(200))
    # padded rows are exact copies (no noise) of real rows, with the same cluster id
    for i in range(200, 256):
        j = int(out.source_indices[i])
        assert torch.equal(out.points[i], out.points[j])
        assert out.cluster_ids[i] == out.cluster_ids[j]


def test_padding_larger_than_frame_cycles_fps_order():
    out = preprocess_radar_frame(_blobs([30, 30]), "vod", 256, _gen())
    counts = torch.bincount(out.source_indices, minlength=60)
    assert int(counts.min()) >= 4 and int(counts.max()) <= 5  # 256 = 60*4 + 16


def test_raises_on_too_few_points_and_single_cluster():
    with pytest.raises(InsufficientPointsError):
        preprocess_radar_frame(_blobs([15, 15]), "vod", 64, _gen())
    with pytest.raises(InsufficientClustersError):
        preprocess_radar_frame(_blobs([80]), "vod", 64, _gen())
    with pytest.raises(ValueError):
        preprocess_radar_frame(_blobs([40, 40]), "unknown", 64, _gen())
