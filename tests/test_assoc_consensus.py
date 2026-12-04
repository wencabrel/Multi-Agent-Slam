import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("kd", Path(__file__).resolve().parents[1] / "experiments/phase65/killer_demo.py")
kd = importlib.util.module_from_spec(_s)
_s.loader.exec_module(kd)
from core.consensus.trajectory_pgo import compose, inverse


def test_consistent_edges_keeps_the_edges_that_land_on_the_placement_and_drops_the_outliers():
    P = [np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]), np.array([[5.0, 40.0, 0.5], [15.0, 40.0, 0.5], [25.0, 40.0, 0.5]])]
    good = [(0, k, 1, k, compose(inverse(P[0][k]), P[1][k])) for k in range(3)]                 # z = pose of (1, k) in the frame of (0, k): lands exactly on the placement
    off_by_100m = (0, 1, 1, 1, compose(inverse(P[0][1]), P[1][1]) + np.array([100.0, 0.0, 0.0]))
    off_by_60deg = (0, 2, 1, 2, compose(inverse(P[0][2]), P[1][2]) + np.array([0.0, 0.0, np.radians(60)]))
    kept = kd.consistent_edges(P, good + [off_by_100m, off_by_60deg])
    assert len(kept) == 3 and all(any(e is g for g in good) for e in kept)
    assert kd.consistent_edges(P, [off_by_100m, off_by_60deg]) == []
