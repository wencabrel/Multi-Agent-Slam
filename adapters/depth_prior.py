"""Monocular image priors for the Phase 3 map optimiser: metric depth (Depth Anything V2 metric outdoor) and a sky / road / building mask (Mask2Former, ADE20K).

What the raw models get wrong, and what this module does about it (measured on NTU4DRadLM cp, 2026-12-02):
  * the depth network has no "infinite" depth: sky pixels come out at 45-53 m (median) -> they are excluded from the valid-depth mask, never used as geometry;
  * the metric head saturates at its training cap (max_depth 80 m; far structure reads 71-80 m) -> depth >= SATURATION * max_depth is not a measurement, excluded;
  * bicubic up-sampling overshoots the cap (83 m) -> bilinear + clamp;
  * the metric scale depends on the focal length of the training images: on the NTU camera (fx 332 px, 87 deg) the raw depth is 2.3x the radar range (median over 40 frames, 2.33 on 40
    held-out frames; only 10 % of radar points within +-25 %).  Depth is scaled by focal_px / REF_FOCAL_PX (REF_FOCAL_PX = 755, fitted on the 40 calibration frames, checked on the held-out
    ones; median error to the radar 123 % -> 33 %, within 25 %: 10 -> 37 %).  `anchor_scale` refines it per frame from the radar (-> 26 % / 48 %);
  * mask edges (trees against sky) blend sky and foreground depth -> the sky mask is dilated before it is used to invalidate depth.
`make_valid` is pure numpy (unit tested); `ImagePriors` wraps the two models.

transformers >= 4.46 is required: 4.44.2 loads the metric checkpoint silently and outputs garbage (ReLU-clamped zeros, max ~6 m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
SEG_MODEL = "facebook/mask2former-swin-large-ade-semantic"
REF_FOCAL_PX = 755.0  # focal length (px, 640 px wide image) the metric depth network behaves as if the camera had; fitted against NTU cp radar ranges
SATURATION = 0.90  # depth >= 0.9 * max_depth (72 m) is the model's cap, not a measurement
SKY_DILATE_PX = (
    5  # sky mask grown by this many pixels before it invalidates depth (tree/sky borders)
)


@dataclass
class Priors:
    depth: np.ndarray  # [H, W] float32 metres, clamped to [0, max_depth]
    valid: np.ndarray  # [H, W] bool: depth is a usable measurement (not sky, not saturated)
    sky: np.ndarray  # [H, W] bool, un-dilated sky mask
    road: np.ndarray  # [H, W] bool
    building: np.ndarray


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0 or not mask.any():
        return mask
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def make_valid(
    depth: np.ndarray,
    sky: np.ndarray,
    max_depth: float,
    saturation: float = SATURATION,
    sky_dilate_px: int = SKY_DILATE_PX,
):
    """depth [H, W] metres (any overshoot allowed), sky [H, W] bool -> (clamped depth, valid mask)."""
    d = np.clip(depth, 0.0, max_depth).astype(np.float32)
    valid = (d < saturation * max_depth) & ~_dilate(sky, sky_dilate_px) & np.isfinite(depth)
    return d, valid


def anchor_scale(
    depth: np.ndarray,
    valid: np.ndarray,
    uv: np.ndarray,
    z: np.ndarray,
    min_points: int = 300,
    max_range: float = 60.0,
    bounds=(0.3, 3.0),
) -> float:
    """per-frame depth scale from radar: median of (radar range along the optical axis) / (image depth) over radar points that project onto valid pixels; 1.0 if fewer than min_points
    (fall back to the global focal scale).  uv [N, 2] integer pixel coordinates (inside the image), z [N] metres.
    """
    ok = valid[uv[:, 1], uv[:, 0]] & (z < max_range) & (z > 3.0)
    if ok.sum() < min_points:
        return 1.0
    return float(np.clip(np.median(z[ok] / depth[uv[ok, 1], uv[ok, 0]]), *bounds))


class ImagePriors:
    def __init__(self, device: str = "cuda", focal_px: float | None = None) -> None:
        """focal_px: the camera's focal length in pixels at the image resolution used (fx); None = no focal correction (depth in the network's own scale)."""
        import torch
        import transformers
        from transformers import (
            AutoImageProcessor,
            AutoModelForDepthEstimation,
            Mask2FormerForUniversalSegmentation,
        )

        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        if (major, minor) < (4, 46):
            raise RuntimeError(
                f"transformers {transformers.__version__}: the metric depth head needs >= 4.46 (4.44 gives silently wrong depth)"
            )
        self.torch, self.device = torch, device
        self.scale = 1.0 if focal_px is None else float(focal_px) / REF_FOCAL_PX
        self.pd = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        self.md = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()
        self.max_depth = float(self.md.config.max_depth)
        self.ps = AutoImageProcessor.from_pretrained(SEG_MODEL)
        self.ms = Mask2FormerForUniversalSegmentation.from_pretrained(SEG_MODEL).to(device).eval()
        ids = self.ms.config.label2id
        self.sky_id, self.road_id, self.building_id = ids["sky"], ids["road"], ids["building"]

    def __call__(self, image) -> Priors:
        """image: PIL RGB image or [H, W, 3] uint8 RGB array."""
        from PIL import Image

        im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
        W, H = im.size
        torch = self.torch
        with torch.no_grad():
            d = self.md(
                pixel_values=self.pd(images=im, return_tensors="pt")["pixel_values"].to(self.device)
            ).predicted_depth
            d = (
                torch.nn.functional.interpolate(
                    d[:, None], size=(H, W), mode="bilinear", align_corners=False
                )[0, 0]
                .cpu()
                .numpy()
            )
            xs = self.ps(images=im, return_tensors="pt")
            o = self.ms(
                pixel_values=xs["pixel_values"].to(self.device),
                pixel_mask=xs["pixel_mask"].to(self.device),
            )
            seg = (
                self.ps.post_process_semantic_segmentation(o, target_sizes=[(H, W)])[0]
                .cpu()
                .numpy()
            )
        sky = seg == self.sky_id
        depth, valid = make_valid(
            d, sky, self.max_depth
        )  # validity from the network's own scale (its cap is in its own units)
        depth = (depth * self.scale).astype(np.float32)
        return Priors(
            depth=depth,
            valid=valid,
            sky=sky,
            road=seg == self.road_id,
            building=seg == self.building_id,
        )
