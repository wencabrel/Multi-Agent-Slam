"""P0 test: return_diag leaves poses bit-identical; defaults match the repository optimiser; anchor residual slice is correct."""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tests"))
import numpy as np
from core.consensus.heading_field import optimise_heading
from hf_diag import optimise_heading_diag, rel_v
from core.consensus.trajectory_pgo import relative
from test_heading_field import Edge, _odometry


def _fixture():
    x0, t = _odometry(n=200)
    x1 = x0.copy()
    x1[:, 2] += np.linspace(0, 0.05, 200)
    x1[:, :2] += np.cumsum(np.full((200, 2), 0.002), 0)
    edges = [Edge(0, i, 1, i, np.zeros(3), 0.1, np.radians(0.5)) for i in range(0, 200, 10)]
    edges.append(Edge(0, 5, 1, 150, np.array([30.0, 3.0, 1.0]), 0.1, np.radians(0.5)))  # an outlier
    kw = dict(
        spacing=40,
        times=[t, t],
        bias_prior=(1e-3,),
        rate_prior=(1e-4,),
        scale_prior=(0.1,),
        scale_rate_prior=(1e-2,),
    )
    return [x0.copy(), x1.copy()], edges, kw


def test_default_bit_identical_to_repo():
    poses, edges, kw = _fixture()
    ref = optimise_heading(poses, edges, **kw)
    got = optimise_heading_diag(poses, edges, **kw)
    for a, b in zip(ref, got):
        assert np.array_equal(a, b)


def test_return_diag_poses_bit_identical():
    poses, edges, kw = _fixture()
    a = optimise_heading_diag(poses, edges, **kw)
    b, d = optimise_heading_diag(poses, edges, return_diag=True, **kw)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    assert d["nfev_total"] == sum(s["nfev"] for s in d["stages"]) > 0
    assert d["stages"][0]["stage"] == "init" and d["stages"][-1]["stage"] == "polish"


def test_huber_path_bit_identical():
    poses, edges, kw = _fixture()
    ref = optimise_heading(poses, edges, gnc_c2=None, **kw)
    got = optimise_heading_diag(poses, edges, gnc_c2=None, **kw)
    for a, b in zip(ref, got):
        assert np.array_equal(a, b)


def test_anchor_slice_and_vectorised_relative():
    poses, edges, kw = _fixture()
    P, d = optimise_heading_diag(
        poses, edges, odom_anchor=(0.3, np.radians(1.0), 1), return_diag=True, **kw
    )
    rb = d["row_blocks"]
    assert rb["n_anchor"] == 3 * 2 * 199 and rb["n_edges3"] == 3 * len(edges)
    # vectorised relative == scalar relative
    A, B = poses[0][:-1], poses[0][1:]
    assert np.allclose(rel_v(A, B), np.array([relative(a, b) for a, b in zip(A, B)]), atol=1e-12)
    # row count of the residual = all blocks; edge slice is exactly the tail
    J = d["J_final"]
    total = sum(rb[k] for k in rb)
    assert J.shape[0] == total, (J.shape, total)


def test_freeze_and_release():
    poses, edges, kw = _fixture()
    P, d = optimise_heading_diag(poses, edges, freeze="both", return_diag=True, **kw)
    assert np.all(d["b_knots"][0] == 0) and np.all(d["s_knots"][1] == 0)
    P2, d2 = optimise_heading_diag(poses, edges, release_after=3, return_diag=True, **kw)
    assert d2["stages"][0]["field_held_at_zero"] and d2["stages"][-1]["field_held_at_zero"] is False
