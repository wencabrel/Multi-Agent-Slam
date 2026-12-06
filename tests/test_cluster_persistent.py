"""core/clusters/persistent.py (docs/design/persistent_clusters.md, ADR 0011)."""

import numpy as np
import pytest

pytest.importorskip("hdbscan")

from core.clusters.persistent import (  # noqa: E402
    K,
    MIN_PERSISTENCE,
    PersistentCluster,
    persistent_clusters,
)


def _se2(yaw, x, y):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = (x, y)
    return T


def _blob(centre, n, rng, sd=0.1):
    p = np.zeros((n, 5))
    p[:, :3] = np.asarray(centre, float) + rng.normal(0, sd, (n, 3))
    p[:, 3:] = rng.normal(0, 1, (n, 2))  # rrv, rcs: ignored by the clustering
    return p


def _scene(poses, seen, n=15, seed=0):
    """World-frame blobs, each observed in the keyframes listed in `seen`, expressed in each
    keyframe's own frame (inverse of the keyframe -> reference pose)."""
    rng = np.random.default_rng(seed)
    out = []
    for k, T in enumerate(poses):
        pts = [_blob(c, n, rng) for c, kfs in seen if k in kfs]
        w = np.concatenate(pts) if pts else np.zeros((0, 5))
        loc = w.copy()
        loc[:, :3] = (w[:, :3] - T[:3, 3]) @ T[:3, :3]  # inv(T) applied to world points
        out.append(loc)
    return out


CENTRES = [(0.0, 0.0, 0.0), (30.0, 0.0, 0.0), (0.0, 30.0, 0.0), (30.0, 30.0, 0.0)]


def test_constants_follow_the_guideline():
    assert K == 5 and MIN_PERSISTENCE == 0.4


def test_persistence_counts_keyframes_and_drops_below_threshold():
    poses = [np.eye(4)] * K
    seen = [
        (CENTRES[0], range(5)),
        (CENTRES[1], {0, 1}),
        (CENTRES[2], {3}),
        (CENTRES[3], {1, 2, 4}),
    ]
    cl = persistent_clusters(_scene(poses, seen), poses)
    got = sorted((round(c.persistence, 3), tuple(np.round(c.centroid[:2]))) for c in cl)
    assert got == [
        (0.4, (30.0, 0.0)),
        (0.6, (30.0, 30.0)),
        (1.0, (0.0, 0.0)),
    ]  # 1-of-5 blob dropped
    assert all(isinstance(c, PersistentCluster) for c in cl)


def test_odometry_accumulation_keeps_static_blobs_as_one_cluster_each():
    poses = [_se2(0.3 * k, 4.0 * k, -2.0 * k) for k in range(K)]  # sensor moves and turns
    cl = persistent_clusters(_scene(poses, [(CENTRES[1], range(5)), (CENTRES[2], range(5))]), poses)
    assert len(cl) == 2 and all(c.persistence == 1.0 for c in cl)
    got = sorted(tuple(np.round(c.centroid[:2])) for c in cl)
    assert got == [(0.0, 30.0), (30.0, 0.0)]
    assert all(c.n_points == 5 * 15 == len(c.members) for c in cl)


def test_a_window_with_a_single_structure_yields_no_cluster():
    """HDBSCAN default (allow_single_cluster=False, not changed: the guideline fixes only
    min_cluster_size and min_samples) never returns the whole data set as one cluster."""
    poses = [np.eye(4)] * K
    assert persistent_clusters(_scene(poses, [(CENTRES[1], range(5))]), poses) == []


def test_wrong_odometry_splits_the_blob():
    true = [_se2(0.0, 6.0 * k, 0.0) for k in range(K)]
    pts = _scene(true, [(CENTRES[0], range(5))])
    cl = persistent_clusters(pts, [np.eye(4)] * K)  # odometry ignored: copies 6 m apart
    assert all(c.persistence < 1.0 for c in cl)


def test_members_index_the_concatenated_input():
    poses = [np.eye(4)] * K
    pts = _scene(poses, [(CENTRES[0], range(5)), (CENTRES[1], {2, 3})])
    allp = np.concatenate(pts)
    for c in persistent_clusters(pts, poses):
        assert np.allclose(allp[c.members, :3].mean(0), c.centroid)


def test_empty_keyframes_are_allowed_and_count_as_unseen():
    poses = [np.eye(4)] * K
    pts = _scene(poses, [(CENTRES[0], {0, 1, 2}), (CENTRES[3], {1, 2})])
    assert len(pts[3]) == 0 and len(pts[4]) == 0
    cl = persistent_clusters(pts, poses)
    assert sorted(c.persistence for c in cl) == [0.4, 0.6]


def test_deterministic():
    poses = [_se2(0.1 * k, 3.0 * k, 0.0) for k in range(K)]
    pts = _scene(poses, [(CENTRES[0], range(5)), (CENTRES[3], {0, 4})], seed=3)
    a, b = persistent_clusters(pts, poses), persistent_clusters(pts, poses)
    assert [(c.persistence, c.n_points) for c in a] == [(c.persistence, c.n_points) for c in b]
    assert all(np.array_equal(x.members, y.members) for x, y in zip(a, b))


def test_bad_input_raises():
    with pytest.raises(ValueError):
        persistent_clusters([], [])
    with pytest.raises(ValueError):
        persistent_clusters([np.zeros((3, 5))], [np.eye(4)])  # one keyframe
    with pytest.raises(ValueError):
        persistent_clusters([np.zeros((3, 5))] * 3, [np.eye(4)] * 2)  # length mismatch
    with pytest.raises(ValueError):
        persistent_clusters([np.zeros((3, 4))] * 2, [np.eye(4)] * 2)  # not (x, y, z, rrv, rcs)
