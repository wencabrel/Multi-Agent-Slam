"""F13 sequence alignment: Viterbi max-marginals on synthetic weak-evidence sequences."""

import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location(
    "f13", Path(__file__).resolve().parents[1] / "experiments/prototypes/p5_snail/f13_sequence.py"
)
f13 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(f13)


def _scene(direction, seed=0, nq=60, nd=80, true_z=2.0):
    g = np.random.default_rng(seed)
    z = g.normal(0.0, 1.0, (nq, nd))
    true = (10 + np.arange(nq)) if direction == 1 else (70 - np.arange(nq))
    z[np.arange(nq), true] += true_z
    rot = np.full((nq, nd), 0.0 if direction == 1 else 180.0)
    return z, rot, true


def test_sequence_beats_single_place_on_weak_evidence_both_directions():
    for d in (1, -1):
        z, rot, true = _scene(d)
        single = np.mean(z.argmax(1) == true)
        a = f13.sequence_scores(z, rot).argmax(1)
        assert np.mean(a == true) >= 0.9 > 0.5 > single  # single-place: ~0.4
        assert np.abs(a - true).max() <= 2  # misses are neighbour keyframes (step 0 / 2 detours)


def test_heading_gate_blocks_wrong_direction_chain():
    z, rot, true = _scene(-1, seed=1)
    rot[:] = 0.0  # registrations say "same direction": opposite chains get no evidence
    out = f13.sequence_scores(z, rot)
    assert np.mean(out.argmax(1) == true) < 0.5


def test_max_marginal_equals_viterbi_path_score():
    z, rot, _ = _scene(1, seed=2, nq=20, nd=30, true_z=1.0)
    mc, ml = f13.marginals(z, rot)
    best = np.maximum(mc.max(axis=(1, 2)), ml)
    assert np.allclose(best, best[0])  # max over ALL states at every q = the Viterbi optimum
