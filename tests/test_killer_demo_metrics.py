import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("kd", Path(__file__).resolve().parents[1] / "experiments/phase65/killer_demo.py")
kd = importlib.util.module_from_spec(_s)
_s.loader.exec_module(kd)


def test_umeyama_recovers_a_rigid_motion_and_ate_is_zero_after_alignment():
    rng = np.random.default_rng(0)
    X = rng.random((200, 2)) * 50
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Y = X @ R.T + np.array([3.0, -8.0])
    Rh, th_ = kd.umeyama2d(X, Y)
    assert np.allclose(Rh, R, atol=1e-9) and np.allclose(th_, [3.0, -8.0], atol=1e-9)
    assert kd.ate(X, Y) < 1e-9
    assert kd.ate(X + rng.normal(0, 1.0, X.shape), Y) > 0.5                      # noise is not aligned away


def test_fscore_is_one_for_identical_maps_zero_for_disjoint_and_respects_the_coverage_mask():
    rng = np.random.default_rng(1)
    ref = kd.voxels(rng.random((3000, 2)) * 100)
    cover = np.ones(len(ref), bool)
    f = kd.fscore(ref, ref, cover, 1.0)
    assert f["fscore"] == 1.0 and f["precision"] == 1.0
    far = kd.fscore(ref + 500.0, ref, cover, 1.0)
    assert far["fscore"] == 0.0
    half = ref[:, 0] < 50
    only_half = kd.fscore(ref[half], ref, cover, 1.0)                              # a map holding half the reference: precision 1, recall ~0.5
    assert only_half["precision"] == 1.0 and 0.35 < only_half["recall"] < 0.65
    assert kd.fscore(ref[half], ref, half, 1.0)["recall"] == 1.0                     # recall only counts reference inside the coverage mask: the half the map holds
    assert kd.fscore(ref[half], ref, ~half, 1.0)["recall"] < 0.05                    # ... and none of the other half
