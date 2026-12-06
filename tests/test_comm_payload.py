"""Tests of core.comm.payload.  Design: docs/design/cluster_fusion.md"""

import numpy as np

from core.comm.payload import (
    ByteMeter,
    pack_broadcast,
    pack_edge,
    pack_poses,
    unpack_broadcast,
    unpack_edge,
    unpack_poses,
)


def test_broadcast_roundtrip_and_size():
    xy = np.random.default_rng(0).uniform(-100, 100, (64, 2))
    ring = np.linspace(0, 5, 10)
    b = pack_broadcast(2, 123, [1.0, -2.0, 0.5], ring, xy)
    assert len(b) == 8 + 12 + 20 + 4 * 64
    s, kf, pose, r, x = unpack_broadcast(b)
    assert (
        (s, kf) == (2, 123)
        and np.allclose(pose, [1.0, -2.0, 0.5])
        and np.allclose(r, ring, atol=5e-3)
        and np.abs(x - xy).max() < 0.1
    )  # fp16 positions: < 0.1 m at 100 m


def test_edge_roundtrip_and_size():
    b = pack_edge(1, 77, 0, 912, [1.5, -2.25, 0.5])
    assert len(b) == 23
    o, ok, t, tk, z = unpack_edge(b)
    assert (o, ok, t, tk) == (1, 77, 0, 912) and np.allclose(z, [1.5, -2.25, 0.5])


def test_poses_roundtrip_and_meter():
    P = np.random.default_rng(1).normal(size=(50, 3))
    b = pack_poses(0, 4, P)
    assert len(b) == 8 + 12 * 50
    s, seq, Q = unpack_poses(b)
    assert (s, seq) == (0, 4) and np.allclose(P, Q, atol=1e-5)
    m = ByteMeter()
    for t in range(30):
        m.add("broadcast", 0, t, 100)
    w = m.per_window(0, 0, 30, 10.0)
    assert np.allclose(w, 100.0) and m.total("broadcast") == 3000
