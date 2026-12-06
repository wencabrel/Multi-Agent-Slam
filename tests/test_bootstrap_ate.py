import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location(
    "bate",
    Path(__file__).resolve().parents[1]
    / "experiments/phase7/heading_selection/scripts/bootstrap_ate.py",
)
bate = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bate)


def test_alignment_removes_a_rigid_motion_exactly():
    rng = np.random.default_rng(0)
    ref = np.cumsum(rng.normal(0, 1, (200, 2)), 0)
    c, s = np.cos(0.7), np.sin(0.7)
    est = ref @ np.array([[c, -s], [s, c]]).T + [12.0, -3.0]
    assert bate.aligned_sq_err(est, ref).max() < 1e-18
    noisy = ref + rng.normal(0, 0.5, ref.shape)
    assert 0.1 < np.sqrt(bate.aligned_sq_err(noisy, ref).mean()) < 0.8
