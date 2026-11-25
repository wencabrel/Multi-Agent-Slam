"""Tests for the SNAIL Phase 5 prototype (docs/design/p5_snail_prototype.md, ADR 0010)."""

import ast
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

D = Path(__file__).resolve().parents[1] / "experiments" / "prototypes" / "p5_snail"


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, D / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


dr = _mod("describe_retrieve")
ev = _mod("evaluate")
bs = _mod("build_submaps")


def _code_tokens(path):
    """Imported modules, string literals (minus the module docstring) and identifiers."""
    tree = ast.parse(path.read_text())
    doc = ast.get_docstring(tree, clean=False)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            out += [node.module or ""] + [a.name for a in node.names]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value != doc:
            out.append(node.value)
        elif isinstance(node, ast.Name):
            out.append(node.id)
        elif isinstance(node, ast.Attribute):
            out.append(node.attr)
    return out


def test_pose_firewall_describe_stage_never_touches_ground_truth():
    tokens = _code_tokens(D / "describe_retrieve.py")
    for forbidden in ("keyframes_gt", "full_trajs", "reference", "read_snail", "utm", "yaw", "_xy"):
        hits = [t for t in tokens if re.search(forbidden, t, re.I)]
        assert not hits, (forbidden, hits)


def test_firewall_check_would_catch_a_leak(tmp_path):
    leak = tmp_path / "leaky.py"
    leak.write_text(
        '"""doc mentions keyframes_gt"""\nimport numpy as np\nx = np.load("a/keyframes_gt.npz")\n'
    )
    assert any("keyframes_gt" in t for t in _code_tokens(leak))
    clean = tmp_path / "clean.py"
    clean.write_text('"""doc mentions keyframes_gt"""\nimport numpy as np\n')
    assert not any("keyframes_gt" in t for t in _code_tokens(clean))


def _scene(seed=0, n=3000):
    g = np.random.default_rng(seed)
    xyz = np.c_[g.uniform(-45, 45, (n, 2)), g.uniform(-2, 2, n)]
    xyz = xyz[np.hypot(xyz[:, 0], xyz[:, 1]) < 49]
    return xyz, xyz[:, 2].copy(), g.normal(0, 3, len(xyz))


def _desc(xyz, z, p):
    return dr.polar_descriptor(xyz, z, p, rings=20, sectors=60, rmax=50.0, zoff=3.0)


def _rot(xyz, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return xyz @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


def test_sc_distance_finds_180_degree_shift():
    xyz, z, p = _scene()
    G, P, occ = _desc(xyz, z, p)
    G2, P2, O2 = _desc(_rot(xyz, 180.0), z, p)
    other = _desc(*_scene(seed=5))
    db = np.stack([G2[None], other[0][None]])
    dbo = np.stack([O2[None], other[2][None]])
    dist, shift = dr.sc_distance(G[None], occ[None], db, dbo)
    assert dist[0] < 1e-9 and dist[1] > 0.05
    assert shift[0] == 30  # 180 deg / 6 deg per sector


def test_gp_channel_changes_distance_when_power_differs():
    xyz, z, p = _scene()
    G, P, occ = _desc(xyz, z, p)
    _, P2, _ = _desc(xyz, z, -p)  # same geometry, power flipped
    q = np.stack([G, P])
    d_same, _ = dr.sc_distance(q, occ[None], q[None], occ[None, None])
    d_flip, _ = dr.sc_distance(q, occ[None], np.stack([G, P2])[None], occ[None, None])
    assert d_same[0] < 1e-9 < d_flip[0]


def test_voxel_reduce_and_keyframes():
    xyz = np.array([[0.1, 0.1, 0.0], [0.2, 0.2, 0.4], [5.0, 5.0, 1.0]])
    m, zmax, pm = bs.voxel_reduce(xyz, np.array([1.0, 3.0, 5.0]), 0.5)
    order = np.argsort(m[:, 0])
    assert np.allclose(zmax[order], [0.4, 1.0]) and np.allclose(pm[order], [2.0, 5.0])
    path = np.array([0.0, 4.0, 9.0, 10.5, 19.0, 21.0])
    assert bs.keyframe_indices(path, 10.0).tolist() == [0, 3, 5]


def test_recall_at_k_counts_only_queries_with_positives():
    q = np.array([[0.0, 0.0], [100.0, 0.0], [500.0, 0.0]])  # last query has no positive
    d = np.array([[3.0, 0.0], [100.0, 30.0], [100.0, 4.0]])
    topk = np.array([[0, 1], [1, 2], [0, 1]])
    rec, n_pos, _, _ = ev.recall_at_k(topk, q, d, 10.0, [1, 2])
    assert n_pos == 2 and rec["R@1"] == pytest.approx(0.5) and rec["R@2"] == pytest.approx(1.0)
