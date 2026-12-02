"""core.map_optimizer.consistency: correct depth in every view is kept; a patch with wrong depth in one view is dropped (GPU test)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _views(N=7, H=96, W=128):
    K = np.array([[110.0, 0, 64.0], [0, 110.0, 48.0], [0, 0, 1.0]])
    poses = np.tile(np.eye(4), (N, 1, 1))
    poses[:, 0, 3] = 0.3 * np.arange(N)                                                   # camera moves 0.3 m along x
    # the world plane z = 8: a camera at x0 sees depth 8 everywhere
    depth = torch.full((N, H, W), 8.0, device="cuda")
    valid = torch.ones(N, H, W, dtype=torch.bool, device="cuda")
    return K, poses, depth, valid


def test_correct_depth_is_kept_and_a_wrong_patch_is_dropped():
    from core.map_optimizer.consistency import consistent_mask

    K, poses, depth, valid = _views()
    wc = torch.tensor(poses, dtype=torch.float32, device="cuda")
    keep, st = consistent_mask(depth, valid, wc, K, stride=4, window=3)
    assert keep[3].float().mean() > 0.9                                                    # an interior view: nearly everything agrees (border pixels leave the neighbours' views)
    bad = depth.clone()
    bad[3, 30:60, 40:90] = 14.0                                                            # view 3 claims the patch is much farther than the other views see it
    keep2, st2 = consistent_mask(bad, valid, wc, K, stride=4, window=3)
    patch = keep2[3, 30 // 4 : 60 // 4, 40 // 4 : 90 // 4]
    rest = keep2[3].clone()
    rest[30 // 4 : 60 // 4, 40 // 4 : 90 // 4] = True
    assert patch.float().mean() < 0.3 and rest.float().mean() > 0.9                        # the wrong patch is mostly rejected, the rest untouched
