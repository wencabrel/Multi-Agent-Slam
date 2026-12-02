"""core.map_optimizer.gaussians.prune_sky_floaters: a Gaussian seen by many cameras and projected into the sky mask of all of them is dropped; a Gaussian projected into a non-sky region is kept."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_sky_floaters_are_pruned_and_ground_gaussians_are_kept():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from core.map_optimizer.gaussians import GaussianModel

    K = np.array([[300.0, 0, 320.0], [0, 300.0, 240.0], [0, 0, 1.0]])
    H, W = 480, 640
    # 7 cameras along x, looking forward (identity rotation, OpenCV: z forward, y down)
    poses = np.tile(np.eye(4), (7, 1, 1))
    poses[:, 0, 3] = 0.3 * np.arange(7)
    # sky mask: top half of every image is sky
    sky = torch.zeros(len(poses), H, W, dtype=torch.bool, device="cuda")
    sky[:, : H // 2] = True
    # one Gaussian far away ABOVE the cameras (projects into the sky mask); one at ground level in front (projects into the ground, which is NOT sky)
    xyz = np.array([[0.5, -5.0, 20.0], [0.5, 2.0, 15.0]])                            # y=-5 is high in the image (above principal point) -> top half; y=+2 at 15 m is below centre
    m = GaussianModel(xyz, np.ones((2, 3)), 10.0)
    # build the rasterizer-style world_view matrices (= (w2c)^T in our convention)
    cams_data = []
    for i in range(len(poses)):
        w2c = np.linalg.inv(poses[i])
        wv = torch.tensor(w2c.T, dtype=torch.float32, device="cuda")
        cams_data.append((wv, K, W, H))
    n_dropped = m.prune_sky_floaters(cams_data, sky, min_views=3, sky_hit_ratio=0.7)
    assert n_dropped == 1 and len(m.xyz) == 1
    # the surviving centre is the ground one
    assert float(m.xyz[0, 2].item()) > 10.0 and float(m.xyz[0, 1].item()) > 0.0
