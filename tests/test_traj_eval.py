"""experiments/front_end/traj_eval.py: metrics on synthetic trajectories."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
_s = importlib.util.spec_from_file_location(
    "te", Path(__file__).resolve().parents[1] / "experiments/front_end/traj_eval.py"
)
te = importlib.util.module_from_spec(_s)
_s.loader.exec_module(te)


def _pose(yaw, x, y):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = (x, y)
    return T


def _circle(n=400, r=50.0):
    a = np.linspace(0, 2 * np.pi, n)
    return np.stack([_pose(ai + np.pi / 2, r * np.cos(ai), r * np.sin(ai)) for ai in a])


def test_integrate_inverts_relative_poses():
    W = _circle()
    W = np.linalg.inv(W[0]) @ W  # relative to start
    rel = np.stack([np.linalg.inv(W[k + 1]) @ W[k] for k in range(len(W) - 1)])  # x_{k+1} = T x_k
    assert np.allclose(te.integrate(rel), W, atol=1e-8)


def test_perfect_estimate_in_other_frame_has_zero_error():
    gt = _circle()
    est = np.linalg.inv(gt[0]) @ gt  # same trajectory, different origin
    m = te.evaluate(est, gt)
    assert m["ate_m"] < 1e-6 and m["rpe_m"] < 1e-6 and m["rpe_deg"] < 1e-4


def test_scale_error_is_detected():
    gt = _circle()
    est = gt.copy()
    est[:, :3, 3] *= 1.05
    m = te.evaluate(est, gt)
    assert m["ate_m"] > 1.0 and m["rpe_m"] > 0.5 and m["rpe_deg"] < 1e-4


def test_interp_gt_matches_samples_and_nan_outside():
    gt = _circle(50)
    t = np.arange(50.0)
    q = np.stack([te.Rotation.from_matrix(T[:3, :3]).as_quat() for T in gt])
    out = te.interp_gt(t, gt[:, :3, 3], q, np.array([-1.0, 3.0, 49.0, 60.0]))
    assert np.isnan(out[0]).all() and np.isnan(out[3]).all()
    assert np.allclose(out[1], gt[3], atol=1e-9) and np.allclose(out[2], gt[49], atol=1e-9)


def test_rpe_frames_matches_loop_definition():
    gt = _circle(300)
    g = np.random.default_rng(0)
    est = gt.copy()
    est[:, :2, 3] += np.cumsum(g.normal(0, 0.05, (300, 2)), 0)  # drifting estimate
    t, r = te.rpe_frames(est, gt, 20)
    errs = [np.linalg.inv(np.linalg.inv(gt[i]) @ gt[i + 20]) @ (np.linalg.inv(est[i]) @ est[i + 20])
            for i in range(280)]  # fmt: skip
    assert np.isclose(t, np.sqrt(np.mean([np.linalg.norm(e[:3, 3]) ** 2 for e in errs])))
    assert te.rpe_frames(gt, gt, 20)[0] < 1e-9
