import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location(
    "ar", Path(__file__).resolve().parents[1] / "experiments/phase7/analyze_results.py"
)
ar = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ar)


def test_ate_is_zero_after_a_rigid_motion_and_not_for_noise():
    rng = np.random.default_rng(0)
    X = rng.random((300, 3)) * 100
    th = 0.8
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Y = X @ R.T + np.array([5.0, -3.0, 1.0])
    assert ar._ate(X, Y) < 1e-9
    assert ar._ate(X + rng.normal(0, 1.0, X.shape), Y) > 0.5


def test_scores_reads_the_two_sessions_and_the_named_results_and_leaves_missing_ones_out():
    d = {
        "fscore": {
            "union": {
                "canteen alone": {"tau1.0": {"fscore": 0.63}},
                "canteen_night alone": {"tau1.0": {"fscore": 0.38}},
                "placement: a + b": {"tau1.0": {"fscore": 0.645}},
                "fused: a + b": {"tau1.0": {"fscore": 0.646}},
                "oracle (reference poses): both sessions": {"tau1.0": {"fscore": 0.649}},
            }
        }
    }
    s = ar._scores(d)
    assert (s["A"], s["B"], s["placement"], s["fused"], s["oracle"]) == (
        0.63,
        0.38,
        0.645,
        0.646,
        0.649,
    )
    assert "naive concatenation" not in s  # not measured for this pair: absent, never filled in


def test_a_pair_that_was_not_fused_is_reported_as_not_available_not_as_a_number():
    rows = ar.table_fusion()
    lib = [
        r
        for r in rows
        if r["pair"] == "library day/night" and r["variant"] == "Phase 6 rule, world field"
    ]
    assert lib and all(v == ar.NA for k, v in lib[0].items() if k not in ("pair", "variant"))
