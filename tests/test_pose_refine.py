"""core.map_optimizer.pose_refine: on a synthetic textured scene with perturbed camera poses the photometric refinement must recover the relative poses (GPU test)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _scene(N=9, H=120, W=160):
    """a textured plane z = 8 m (camera frame of the first camera) seen by N cameras moving 0.15 m apart along x; images rendered by sampling a smooth texture."""
    K = np.array([[140.0, 0, 80.0], [0, 140.0, 60.0], [0, 0, 1.0]])
    rng = np.random.default_rng(0)
    tex = torch.tensor(rng.random((1, 3, 64, 64)), dtype=torch.float32, device="cuda")
    tex = torch.nn.functional.interpolate(tex, scale_factor=4, mode="bicubic", align_corners=False)
    tex = torch.nn.functional.avg_pool2d(tex, 5, 1, 2)
    poses, imgs = [], []
    vs, us = torch.meshgrid(
        torch.arange(H, device="cuda").float(),
        torch.arange(W, device="cuda").float(),
        indexing="ij",
    )
    ray = torch.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], torch.ones_like(us)], -1)
    for n in range(N):
        T = np.eye(4)
        T[0, 3] = 0.15 * n
        poses.append(T)
        P = ray * 8.0 + torch.tensor(
            T[:3, 3], dtype=torch.float32, device="cuda"
        )  # world point where this camera's ray meets the plane z = 8: camera position + ray * 8
        gx, gy = P[..., 0] / 12.0, P[..., 1] / 9.0  # texture coordinates over a 24 x 18 m patch
        imgs.append(
            torch.nn.functional.grid_sample(
                tex, torch.stack([gx, gy], -1)[None], align_corners=True
            )[0]
        )
    depth = torch.full((N, H, W), 8.0, device="cuda")
    return (
        K,
        np.stack(poses),
        torch.stack(imgs),
        depth,
        torch.ones(N, H, W, dtype=torch.bool, device="cuda"),
    )


def test_refinement_recovers_perturbed_relative_poses():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from core.map_optimizer.pose_refine import refine

    K, poses, imgs, depth, valid = _scene()
    rng = np.random.default_rng(1)
    bad = poses.copy()
    err = rng.normal(
        0, 0.03, (len(poses), 3)
    )  # 3 cm translation error per image (about 4-8 px at 8 m with this focal length)
    bad[:, :3, 3] += err

    def rel_err(
        P,
    ):  # error of the relative translations between consecutive images (the gauge is free)
        d = np.diff(P[:, :3, 3], axis=0) - np.diff(poses[:, :3, 3], axis=0)
        return float(np.linalg.norm(d, axis=1).mean())

    before = rel_err(bad)
    ref, _ = refine(
        bad,
        imgs,
        depth,
        valid,
        K,
        window=3,
        levels=(1, 0),
        iters=(250, 200),
        n_pix=2500,
        prior=(0.2, 0.05),
        smooth=(0.3, 0.05),
    )
    after = rel_err(ref)
    assert after < 0.5 * before, (before, after)
