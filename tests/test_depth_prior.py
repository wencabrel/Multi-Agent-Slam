"""adapters.depth_prior.make_valid: sky depth, the 80 m cap and bicubic overshoot must never reach the geometry (no models needed)."""

import numpy as np

from adapters.depth_prior import make_valid


def test_sky_saturation_and_overshoot_are_excluded():
    H, W = 60, 80
    depth = np.full((H, W), 20.0)
    depth[:20] = 48.0                       # what the network says for sky (45-53 m measured), plausible-looking
    sky = np.zeros((H, W), bool)
    sky[:20] = True
    depth[30:40, 10:20] = 79.6              # far structure at the cap
    depth[45:50, 60:65] = 83.3              # bicubic overshoot above the cap
    d, valid = make_valid(depth, sky, max_depth=80.0)
    assert d.max() <= 80.0                                            # clamped
    assert not valid[:20].any()                                       # no sky pixel is geometry
    assert not valid[20:25].any()                                     # and the border is dilated away (SKY_DILATE_PX = 5)
    assert not valid[30:40, 10:20].any() and not valid[45:50, 60:65].any()   # saturated
    assert valid[60 - 5 : 60, 30:50].all() and valid[28:29, 30:50].all()      # ordinary 20 m pixels stay valid


def test_nan_is_invalid():
    depth = np.full((10, 10), 10.0)
    depth[3, 3] = np.nan
    _, valid = make_valid(depth, np.zeros((10, 10), bool), 80.0)
    assert not valid[3, 3] and valid.sum() == 99


def test_anchor_scale():
    from adapters.depth_prior import anchor_scale

    H, W = 50, 60
    depth = np.full((H, W), 20.0)
    valid = np.ones((H, W), bool)
    uv = np.stack([np.arange(400) % W, (np.arange(400) // W) % H], 1)
    z = np.full(400, 10.0)                                   # radar says half the image depth
    assert abs(anchor_scale(depth, valid, uv, z) - 0.5) < 1e-6
    assert anchor_scale(depth, valid, uv[:100], z[:100]) == 1.0          # too few points: fall back
    valid[:, :30] = False
    assert anchor_scale(depth, valid, uv, z, min_points=300) == 1.0      # most points on invalid pixels: fall back
