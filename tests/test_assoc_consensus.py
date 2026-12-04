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


def test_place_by_votes_finds_the_offset_most_queries_agree_on_even_when_the_best_scoring_candidates_are_wrong():
    rng = np.random.default_rng(0)
    n = 20
    P0 = [np.c_[np.arange(n) * 10.0, np.zeros(n), np.zeros(n)], np.c_[np.arange(n) * 10.0, np.zeros(n), np.zeros(n)]]     # two sessions in their own frames
    true_off = np.array([55.0, -20.0, 0.7])                                                                     # session 1's frame -> session 0's frame
    hyps = []
    for q in range(n):                                                                                           # query q of session 0 against database nodes of session 1
        k_true = q
        z_true = compose(inverse(P0[1][k_true]), compose(inverse(true_off), P0[0][q]))                            # pose of (0, q) in the frame of (1, k_true)
        hyps.append((1, k_true, 0, q, z_true, 0.40))                                                              # the correct candidate has a LOWER score than the wrong ones
        for _ in range(4):
            k = int(rng.integers(0, n))
            hyps.append((1, k, 0, q, np.array([rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(-3, 3)]), 0.55 + 0.1 * rng.random()))
    P, support, edges = kd.place_by_votes(P0, hyps)
    assert support >= 18, support                                                                                 # nearly every query votes for the true offset
    placed = P[1][:, :2]
    expect = np.array([compose(true_off, p)[:2] for p in P0[1]])
    assert np.abs(placed - expect).max() < 1.0
    assert len({(e[2], e[3]) for e in edges}) == len(edges)                                                       # one edge per supporting query
