"""experiments/phase5/invariance_eval.py helpers (keyframes, cells, IoU, matching)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hdbscan")
_s = importlib.util.spec_from_file_location(
    "inv", Path(__file__).resolve().parents[1] / "experiments/phase5/invariance_eval.py"
)
inv = importlib.util.module_from_spec(_s)
_s.loader.exec_module(inv)


def test_keyframes_every_spacing_along_the_path():
    p = np.c_[np.linspace(0, 100, 1001), np.zeros(1001), np.zeros(1001)]  # 0.1 m steps
    k = inv.keyframes(p, 10.0)
    assert list(np.round(p[k, 0], 6)) == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def test_keyframes_skip_ahead_after_a_jump():
    p = np.c_[[0.0, 5.0, 37.0, 41.0], np.zeros(4), np.zeros(4)]
    assert list(inv.keyframes(p, 10.0)) == [0, 2, 3]  # 37 passes 10, 20, 30; next is 40


def test_iou_known_values():
    a = inv.cells(np.array([[0.5, 0.5], [1.5, 0.5]]))
    b = inv.cells(np.array([[1.5, 0.5], [2.5, 0.5]]))
    assert inv.iou(a, a) == 1.0 and inv.iou(a, b) == pytest.approx(1 / 3)


def test_match_respects_radius_and_takes_nearest():
    ka = [inv.cells(np.array([[0.5, 0.5]])), inv.cells(np.array([[10.5, 0.5]]))]
    kb = [inv.cells(np.array([[0.5, 0.5]])), inv.cells(np.array([[1.5, 0.5]]))]
    r = inv.match_iou(
        np.array([[0.0, 0.0], [10.0, 0.0]]), np.array([[0.5, 0.0], [3.0, 0.0]]), ka, kb, r=2.0
    )
    assert r[0] == 1.0 and np.isnan(r[1])
    assert np.isnan(
        inv.match_iou(np.array([[0.0, 0.0]]), np.zeros((0, 2)), ka[:1], [], r=2.0)
    ).all()
