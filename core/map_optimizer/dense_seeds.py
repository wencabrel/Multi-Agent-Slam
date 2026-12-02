"""Design: docs/design/map_optimizer.md

Dense Visual Seeds: own algorithm (not the paper).  Every pixel with a valid metric depth (radar-anchored, sky/saturation excluded) back-projects to a 3D world seed carrying its RGB and semantic
class.  Radar returns are kept as high-confidence seeds.  Voxelising the union gives the Gaussian initialisation.  Centres are frozen (or on a very small learning rate) during training; the map is
geometrically set by depth, and the photometric loss only refines colour and opacity.  This replaces 3DGS's gradient-driven densification, which is what degraded precision in every ablation I ran.

Measured defect it addresses: in the multi-session cp hold-out (2026-12-02), the map covers walls / road but is empty on trees / foliage / facades (the radar's blind set).  Pixel back-projection
through the anchored depth fills exactly that, with no reliance on photometric-driven densification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRIDE = 4                                                  # pixel stride when back-projecting (every STRIDE-th in each axis): 480x640/16 = 19 200 seeds per image before voxel
OPACITY_BY_CLASS = {"radar": 0.70, "building": 0.35, "road": 0.35, "other": 0.12}
SCALE_BY_CLASS = {"radar": 0.20, "building": 0.35, "road": 0.25, "other": 0.30}        # initial Gaussian scale (m), class-specific; voxel is the real floor on distance to neighbour


@dataclass
class Seeds:
    xyz: np.ndarray                                         # [N, 3]
    rgb: np.ndarray                                         # [N, 3] in [0, 1]
    cls: np.ndarray                                         # [N] uint8: 0 = other, 1 = road, 2 = building, 3 = radar, 4 = sky (renderable far plane, never exported as map)
    scale0: np.ndarray                                      # [N] initial Gaussian isotropic scale (m)
    opacity0: np.ndarray                                    # [N] initial opacity in (0, 1)


def _world_ray(K, dist, uv):
    """calibrated normalised ray in the camera frame (OpenCV)."""
    import cv2

    return cv2.undistortPoints(uv.astype(np.float64)[:, None], K, dist)[:, 0]


def seeds_from_image(prior, world_cam, K, dist, image_bgr, stride=STRIDE, max_depth=30.0, sky_depth=120.0, far_min=20.0, far_max=60.0):
    """prior: depth m, valid, sky, road, building (masks).  world_cam: 4x4 OpenCV pose.  Three kinds of seeds per image:
      * valid pixels (near geometry): back-projected at their depth; class road / building / other,
      * sky pixels: on a far plane (sky_depth) so the renderer has a sky; class 4 (never part of the exported map),
      * every other non-sky pixel (valid depth beyond max_depth, saturated far structure, sky-edge blends): depth clipped to [far_min, far_max]; class 0 ('other').  (Dropping these left black holes
        over every distant building and tree line: found by rendering a view from its own seeds.)
    -> world xyz, rgb, class, footprint (m)."""
    H, W = prior.depth.shape
    vs, us = np.mgrid[0 : H : stride, 0 : W : stride]
    vs, us = vs.ravel(), us.ravel()
    near = prior.valid[vs, us] & (prior.depth[vs, us] <= max_depth) & (prior.depth[vs, us] >= 1.0)
    sky = prior.sky[vs, us]
    far = ~near & ~sky
    d = np.where(near, prior.depth[vs, us], np.where(sky, sky_depth, np.clip(prior.depth[vs, us], far_min, far_max)))
    keep = near | sky | far
    rej = getattr(prior, "reject", None)                          # optional [H, W] bool: pixels the multi-view consistency filter rejected produce NO seed (other views fill the hole)
    if rej is not None:
        keep &= ~rej[vs, us]
    u, vi, d = us[keep], vs[keep], d[keep]
    ray = _world_ray(K, dist, np.stack([u, vi], 1))
    pcam = np.concatenate([ray * d[:, None], d[:, None]], 1)
    W_ = pcam @ world_cam[:3, :3].T + world_cam[:3, 3]
    rgb = image_bgr[vi, u][:, ::-1] / 255.0
    bld = prior.building[vi, u] & near[keep]
    road = prior.road[vi, u] & near[keep]
    cls = np.where(sky[keep], 4, np.where(bld, 2, np.where(road, 1, 0))).astype(np.uint8)
    fp = (stride * d / K[0, 0]).astype(np.float32)                 # world footprint (m) of one seed's pixel block at its depth: stride pixels * depth / focal
    return W_.astype(np.float32), rgb.astype(np.float32), cls, fp


def seeds_from_radar(xyz_world, rgb=None):
    n = len(xyz_world)
    if rgb is None:
        rgb = np.full((n, 3), 0.5, np.float32)
    cls = np.full(n, 3, np.uint8)
    return xyz_world.astype(np.float32), rgb.astype(np.float32), cls, np.full(n, 0.2 / 0.6, np.float32)


def voxel_dedup(xyz, rgb, cls, fp, voxel=0.15):
    """voxel-downsample keeping, in each voxel, the highest-priority class (radar > building > road > other) and, among equals, the seed with the SMALLEST footprint (the most precise: nearest to its camera)."""
    rank = np.array([1, 2, 3, 4, 0], np.int32)[cls]              # other 1, road 2, building 3, radar 4, sky 0 (lowest)
    k = np.floor(xyz / voxel).astype(np.int64)
    k -= k.min(0)
    key = (k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]) * (k[:, 2].max() + 1) + k[:, 2]
    order = np.lexsort((fp, -rank))                         # primary: rank descending; secondary: footprint ascending
    _, idx = np.unique(key[order], return_index=True)
    sel = order[idx]
    return xyz[sel], rgb[sel], cls[sel], fp[sel]


def build(xyz, rgb, cls, fp, voxel=0.15, scale_k=1.0, scale_min=0.03, scale_max=0.5, op_img=0.7, op_sky=0.9):
    """Gaussian scale from each seed's own pixel footprint (scale_k * footprint, clipped; sky up to 3 m); radar seeds 0.2 m.  Opacity: image seeds come from visible surfaces so they start opaque."""
    xyz, rgb, cls, fp = voxel_dedup(xyz, rgb, cls, fp, voxel)
    op_by = np.array([op_img, op_img, op_img, OPACITY_BY_CLASS["radar"], op_sky], np.float32)
    op = op_by[cls]
    sc = np.where(cls == 3, 0.2, np.where(cls == 4, np.clip(scale_k * fp, scale_min, 3.0), np.clip(scale_k * fp, scale_min, scale_max))).astype(np.float32)
    return Seeds(xyz=xyz, rgb=rgb, cls=cls, scale0=sc, opacity0=op)
