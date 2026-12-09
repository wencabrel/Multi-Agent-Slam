"""scripts/viewer/build_scene.py: the small geometry helpers of the scene exporter."""

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "build_scene", Path(__file__).resolve().parents[1] / "scripts/viewer/build_scene.py"
)
bs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bs)


def test_heading_of_straight_lines():
    n = 60
    east = np.c_[np.linspace(0, 30, n), np.zeros(n), np.zeros(n)]
    north = np.c_[np.zeros(n), np.linspace(0, 30, n), np.zeros(n)]
    assert np.allclose(bs.heading_from_positions(east), 0.0, atol=1e-9)
    assert np.allclose(bs.heading_from_positions(north), np.pi / 2, atol=1e-9)


def test_heading_is_held_while_standing_still():
    p = np.r_[
        np.c_[np.linspace(0, 10, 40), np.zeros(40), np.zeros(40)],
        np.tile([[10.0, 0.0, 0.0]], (40, 1)),
    ]
    h = bs.heading_from_positions(p)
    assert np.allclose(
        h, 0.0, atol=1e-9
    )  # the stationary tail keeps the last direction of travel, it does not jump to 0 by accident of atan2(0, 0)
    q = np.r_[
        np.c_[np.zeros(40), np.linspace(0, 10, 40), np.zeros(40)],
        np.tile([[0.0, 10.0, 0.0]], (40, 1)),
    ]
    assert np.allclose(bs.heading_from_positions(q)[-1], np.pi / 2, atol=1e-9)


def test_voxel_keys_group_points_by_voxel():
    pts = np.array([[0.01, 0.02, 0.03], [0.20, 0.10, 0.20], [0.30, 0.01, 0.01], [-0.01, 0.0, 0.0]])
    k = bs.voxel_keys(pts, 0.25)
    assert k[0] == k[1]  # same 0.25 m voxel
    assert (
        len({int(x) for x in k}) == 3
    )  # the point at x = 0.30 and the one at x = -0.01 are in other voxels


def test_voxel_keys_are_unique_per_voxel_over_a_wide_area():
    g = (
        np.stack(
            np.meshgrid(np.arange(-40, 40, 0.25), np.arange(-40, 40, 0.25), [0.0, 1.0]), -1
        ).reshape(-1, 3)
        + 0.05
    )
    assert len(np.unique(bs.voxel_keys(g, 0.25))) == len(g)
