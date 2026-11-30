"""Tests of core.fusion.cluster_matching (synthetic).  Design: docs/design/cluster_matching.md"""

import numpy as np

from core.fusion.cluster_matching import ClusterSet, match_clusters, refine_transform


def _rot(a, t):
    T = np.eye(3)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T[:2, 2] = t
    return T


def _sets(n=60, seed=0):
    r = np.random.default_rng(seed)
    xy = r.uniform(-50, 50, (n, 2))
    d = r.normal(size=(n, 16))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return xy, d


def test_recovers_identity_pairs():
    xy, d = _sets()
    T = _rot(0.3, [5.0, -2.0])
    a = ClusterSet(xy, d, np.ones(60))
    b = ClusterSet(xy @ T[:2, :2].T + T[:2, 2], d, np.ones(60))
    m = match_clusters(a, b, T)
    assert len(m) == 60 and (m[:, 0] == m[:, 1]).all()


def test_descriptor_term_rejects_and_tier_b_ignores_it():
    xy, d = _sets()
    a = ClusterSet(xy, d, np.ones(60))
    b = ClusterSet(xy.copy(), -d, np.ones(60))       # cosine -1 everywhere
    assert len(match_clusters(a, b, np.eye(3))) == 0
    assert len(match_clusters(a, b, np.eye(3), tier="B")) == 60


def test_persistence_gate():
    xy, d = _sets()
    p = np.ones(60)
    p[:10] = 0.4                                     # not strictly above 0.4
    m = match_clusters(ClusterSet(xy, d, p), ClusterSet(xy, d, np.ones(60)), np.eye(3))
    assert len(m) == 50 and (m[:, 0] >= 10).all()


def test_refine_removes_a_registration_offset():
    xy, _ = _sets(200, 1)
    T = _rot(0.1, [3.0, 1.0])
    b = xy @ T[:2, :2].T + T[:2, 2]
    T0 = _rot(0.1, [4.5, 2.0])                       # 1.8 m off: wider than the 2 m gate would allow after rotation
    Tr = refine_transform(xy, b, T0)
    err = np.linalg.norm(xy @ Tr[:2, :2].T + Tr[:2, 2] - b, axis=1)
    assert err.max() < 0.05
