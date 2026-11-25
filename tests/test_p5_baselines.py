"""Correctness tests for the caveat-closure baselines (experiments/prototypes/p5_snail).

Each test checks a property a wrong implementation would fail:
- Scan Context equals the OFFICIAL implementation (gisbi-kim/scancontext Distance_SC.py, copied
  verbatim below as the reference);
- CartContext: the double-flipped query matches a 180-degree-rotated place, the plain one does not;
- RING++: invariant to rotation AND translation of the scene; discriminates other scenes;
- sequence filter: hand-computed diagonal / anti-diagonal averages;
- variant builder: 20-most-recent-points-per-voxel cap.
"""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("skimage")

D = Path(__file__).resolve().parents[1] / "experiments" / "prototypes" / "p5_snail"


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, D / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ds = _mod("describe_suite")
bv = _mod("build_variants")


def official_distance_sc(sc1, sc2):
    """Verbatim logic of gisbi-kim/scancontext python/Distance_SC.py @93672835."""
    num_sectors = sc1.shape[1]
    sim_for_each_cols = np.zeros(num_sectors)
    for i in range(num_sectors):
        sc1 = np.roll(sc1, 1, axis=1)
        sum_of_cos_sim, num_col_engaged = 0, 0
        for j in range(num_sectors):
            c1, c2 = sc1[:, j], sc2[:, j]
            if (~np.any(c1)) or (~np.any(c2)):
                continue
            sum_of_cos_sim += np.dot(c1, c2) / (np.linalg.norm(c1) * np.linalg.norm(c2))
            num_col_engaged += 1
        sim_for_each_cols[i] = sum_of_cos_sim / num_col_engaged
    return 1 - max(sim_for_each_cols)


def _scene(seed, n=2500, r=45):
    g = np.random.default_rng(seed)
    xy = g.uniform(-r, r, (n, 2))
    xy = xy[np.hypot(*xy.T) < r]
    z = g.uniform(-2.5, 2.5, len(xy))
    return dict(
        xyz=np.c_[xy, z],
        zmax=z,
        raw_sum=g.uniform(5, 30, len(xy)),
        norm_mean=g.normal(0, 3, len(xy)),
    )


def _rot(s, deg, t=(0.0, 0.0)):
    c, si = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    xyz = s["xyz"] @ np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]]).T + np.array([t[0], t[1], 0.0])
    return dict(s, xyz=xyz)


def test_scan_context_equals_official_implementation():
    descs = [ds.sc_desc(_scene(k, n=600), 50.0) for k in range(4)]
    G = np.array([d[0] for d in descs])
    occ = np.array([d[2] for d in descs])
    ours = ds.sc_matrix(G, occ, G, occ)  # [N, K=rings, S], as run_pair passes it
    ref = np.array(
        [[official_distance_sc(G[i].copy(), G[j].copy()) for j in range(4)] for i in range(4)]
    )
    assert np.allclose(ours, ref, atol=1e-5), (ours, ref)


def test_cartcontext_double_flip_matches_reverse_viewpoint():
    s = _scene(1, r=14)
    a, b = ds.cc_desc(s), ds.cc_desc(_rot(s, 180.0))
    plain = ds.cosine_dist(a[None], b[None])[0, 0]
    flipped = ds.cosine_dist(a[None, ::-1, ::-1].copy(), b[None])[0, 0]
    assert flipped < 1e-6 < plain
    empty = ds.cc_desc(dict(xyz=np.zeros((0, 3)), raw_sum=np.zeros(0)))
    assert np.all(empty == -1.0)


def _structured(seed):
    """Walls + poles. Uniform random clouds are statistically identical, so a Radon/FFT-magnitude
    descriptor cannot (and should not) separate them; structured scenes are the valid test."""
    g = np.random.default_rng(seed)
    pts = []
    for _ in range(6):
        a, c, L = g.uniform(0, np.pi), g.uniform(-30, 30, 2), g.uniform(10, 30)
        s = np.linspace(-L / 2, L / 2, 200)
        pts.append(np.c_[c[0] + s * np.cos(a), c[1] + s * np.sin(a)])
    pts.append(g.uniform(-35, 35, (60, 2)))
    xy = np.concatenate(pts)
    xy = xy[np.hypot(*xy.T) < 44]
    return dict(xyz=np.c_[xy, np.zeros(len(xy))])


def test_ring_invariant_to_rotation_and_translation():
    s = _structured(1)
    moved = [
        _rot(s, 73.0),
        _rot(s, 0.0, t=(3.0, -2.0)),
        _rot(s, 73.0, t=(3.0, -2.0)),
        _rot(s, 180.0, t=(4.0, 1.0)),
    ]
    others = [_structured(2), _structured(3)]
    d = ds.ring_matrix([ds.ring_desc(s, 50.0)], [ds.ring_desc(x, 50.0) for x in moved + others])[0]
    assert d[:4].max() < d[4:].min() - 0.03, d


def test_sequence_filter_diagonals():
    M = np.arange(16, dtype=float).reshape(4, 4)
    same = ds.seq_filter(M, +1, w=2)
    opp = ds.seq_filter(M, -1, w=2)
    assert same[2, 2] == pytest.approx((M[2, 2] + M[1, 1]) / 2)
    assert opp[2, 1] == pytest.approx((M[2, 1] + M[1, 2]) / 2)
    assert same[0, 3] == M[0, 3]  # boundary: only available terms


def test_voxel_cap_keeps_most_recent_points():
    loc = np.tile([[0.2, 0.2, 0.0]], (30, 1))
    raw = np.arange(30, dtype=float)
    order = np.arange(30)  # later index = more recent frame
    _, _, n, rs, _ = bv.reduce_voxels(loc, raw, raw, order, vox=1.0, cap=20)
    assert n.tolist() == [20] and rs[0] == pytest.approx(raw[10:].sum())


def test_describe_suite_never_touches_ground_truth():
    tree = ast.parse((D / "describe_suite.py").read_text())
    doc = ast.get_docstring(tree, clean=False)
    toks = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value != doc:
            toks.append(node.value)
        elif isinstance(node, ast.Name):
            toks.append(node.id)
        elif isinstance(node, ast.Attribute):
            toks.append(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            toks += [getattr(node, "module", "") or ""] + [a.name for a in node.names]
    for bad in ("keyframes_gt", "gt_xy", "gt_heading", "yaw", "full_trajs", "reference", "gps"):
        assert not [t for t in toks if bad in t.lower()], bad
