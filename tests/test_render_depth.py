"""GaussianModel.render_depth: the alpha-weighted depth of an opaque Gaussian blob equals its camera-space z; gradients reach the Gaussian centres (GPU test)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_depth_render_matches_geometry_and_is_differentiable():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from core.map_optimizer.gaussians import GaussianModel
    from core.map_optimizer.geometry import rasterizer_matrices

    K = np.array([[332.2, 0, 333.0], [0, 332.6, 241.0], [0, 0, 1.0]])
    W, H = 640, 480
    wv, full, ctr, tx, ty = rasterizer_matrices(np.eye(4), K, (W, H))
    T = lambda a: torch.tensor(a, dtype=torch.float32, device="cuda")
    cam = {
        "world_view": T(wv),
        "full_proj": T(full),
        "center": T(ctr),
        "tanx": float(tx),
        "tany": float(ty),
        "W": W,
        "H": H,
    }
    pts = np.array([[0.0, 0.0, 10.0], [3.0, 1.0, 20.0], [-4.0, -1.0, 6.0]])
    m = GaussianModel(
        np.concatenate([pts, pts + [0.02, 0, 0], pts + [0, 0.02, 0], pts + [0, 0, 0.02]]),
        np.ones((12, 3)),
        10.0,
    )
    with torch.no_grad():
        m.scaling[:] = np.log(0.3)
        m.opacity[:] = 6.0
    d, a = m.render_depth(cam)
    for p in pts:
        u, v = int(K[0, 0] * p[0] / p[2] + K[0, 2]), int(K[1, 1] * p[1] / p[2] + K[1, 2])
        assert abs(float(d[0, v, u]) - p[2]) < 0.15 and float(a[0, v, u]) > 0.5, (
            p,
            float(d[0, v, u]),
            float(a[0, v, u]),
        )
    d.sum().backward()
    assert m.xyz.grad is not None and float(m.xyz.grad.abs().sum()) > 0
