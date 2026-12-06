"""core.map_optimizer.geometry / gaussians: the rasterizer camera must agree with the pinhole model (principal point off-centre), and the map metrics must behave (GPU test, skipped without CUDA)."""

import numpy as np
import pytest

from core.map_optimizer.geometry import fscore_cd_mhd, rasterizer_matrices


def test_fscore_identity_and_offset():
    rng = np.random.default_rng(0)
    p = rng.random((2000, 3)) * 10
    r = fscore_cd_mhd(p, p)
    assert r["fscore"] == 1.0 and r["cd"] == 0.0
    r = fscore_cd_mhd(
        p + np.array([0.5, 0, 0]), p, tau=0.3
    )  # shifted by more than tau: nothing matches except by chance
    assert r["fscore"] < 0.2 and r["mhd"] > 0.1


def test_rasterizer_matches_pinhole_with_offcentre_principal_point():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from core.map_optimizer.gaussians import GaussianModel

    K = np.array([[332.2, 0, 333.0], [0, 332.6, 241.0], [0, 0, 1.0]])
    W, H = 640, 480
    wc = np.eye(4)  # camera at the origin, OpenCV axes
    pts = np.array([[2.0, 1.0, 10.0], [-3.0, -1.5, 8.0], [0.0, 0.0, 15.0]])
    wv, full, ctr, tx, ty = rasterizer_matrices(wc, K, (W, H))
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
    for p in pts:
        m = GaussianModel(
            np.array([p, p + [0.001, 0, 0], p + [0, 0.001, 0], p + [0, 0, 0.001]]),
            np.ones((4, 3)),
            10.0,
        )
        m.scaling.data[:] = np.log(0.15)
        m.opacity.data[:] = 5.0
        img, _, _ = m.render(cam)
        a = img.detach().sum(0).cpu().numpy()
        v, u = np.unravel_index(np.argmax(a), a.shape)
        ue, ve = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
        assert abs(u - ue) < 1.5 and abs(v - ve) < 1.5, (p, (u, v), (ue, ve))


def test_voxel_down_keeps_the_strongest_return_per_voxel():
    import sys

    sys.path.insert(0, "experiments/phase3")
    from stage1 import voxel_down

    p = np.array([[0.05, 0.05, 0.05], [0.06, 0.06, 0.06], [5.0, 5.0, 5.0]])
    out = voxel_down(p, 0.25, score=np.array([1.0, 9.0, 3.0]))
    assert (
        len(out) == 2
        and any(np.allclose(o, [0.06, 0.06, 0.06]) for o in out)
        and not any(np.allclose(o, [0.05, 0.05, 0.05]) for o in out)
    )


def test_support_pruning_removes_only_unsupported_gaussians():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from scipy.spatial import cKDTree

    from core.map_optimizer.gaussians import GaussianModel

    seeds = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    xyz = np.concatenate(
        [seeds + 0.1, [[0.0, 0.0, 30.0]]]
    )  # three Gaussians near seeds, one floater 30 m above
    m = GaussianModel(xyz, np.ones((4, 3)), 10.0)
    assert m.prune_unsupported(cKDTree(seeds), 0.5) == 1 and len(m.xyz) == 3
