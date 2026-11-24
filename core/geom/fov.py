"""Radar horizontal field-of-view cones and their shared-area fraction (2D, BEV).

Design: docs/design/fov_geometry.md. Evaluation / experiment selection only;
never import from core/descriptors or core/clusters.

Frame convention: sensor x forward, y left (checked against the radar->camera
calibrations of NTU4DRadLM and TJ4DRadSet). A pose is (x, y, yaw) in a shared
2D frame, yaw measured counter-clockwise from +x.

A cone is the circular sector {p : |p - c| <= r_max, |bearing(p - c) - yaw| <= hfov/2}.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FovCone:
    hfov_rad: float  # full horizontal field of view
    r_max: float  # metres

    def __post_init__(self) -> None:
        if not 0.0 < self.hfov_rad <= 2.0 * np.pi:
            raise ValueError(f"hfov_rad must be in (0, 2*pi], got {self.hfov_rad}")
        if not self.r_max > 0.0:
            raise ValueError(f"r_max must be > 0, got {self.r_max}")

    @property
    def area(self) -> float:
        """Exact sector area: (hfov / 2) * r_max^2."""
        return 0.5 * self.hfov_rad * self.r_max**2


def wrap_angle(a: np.ndarray | float) -> np.ndarray:
    """Wrap angles to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def in_cone(points_xy: np.ndarray, pose: np.ndarray, cone: FovCone) -> np.ndarray:
    """Boolean mask of which world points [P, 2] lie inside the cone at pose (x, y, yaw)."""
    d = np.asarray(points_xy, dtype=np.float64) - np.asarray(pose[:2], dtype=np.float64)
    r2 = np.einsum("...i,...i->...", d, d)
    bearing = np.arctan2(d[..., 1], d[..., 0])
    inside_angle = np.abs(wrap_angle(bearing - pose[2])) <= 0.5 * cone.hfov_rad
    # The apex itself has undefined bearing; count it as inside.
    return (r2 <= cone.r_max**2) & (inside_angle | (r2 == 0.0))


def cone_samples(cone: FovCone, resolution: float) -> np.ndarray:
    """Cell centres of a square grid (spacing `resolution`) that fall inside the cone
    placed at the origin facing +x. Returns [S, 2]. Each sample stands for resolution^2 m^2."""
    if not resolution > 0.0:
        raise ValueError(f"resolution must be > 0, got {resolution}")
    r = cone.r_max
    n = int(np.ceil(r / resolution))
    c = (np.arange(-n, n) + 0.5) * resolution  # cell centres covering [-r, r]
    gx, gy = np.meshgrid(c, c, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    return pts[in_cone(pts, np.zeros(3), cone)]


def _to_world(local_xy: np.ndarray, pose: np.ndarray) -> np.ndarray:
    c, s = np.cos(pose[2]), np.sin(pose[2])
    rot = np.array([[c, -s], [s, c]])
    return local_xy @ rot.T + np.asarray(pose[:2], dtype=np.float64)


def shared_fov_fraction(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
    cone: FovCone,
    resolution: float,
    samples: np.ndarray | None = None,
) -> float:
    """area(cone_A ∩ cone_B) / area(cone_A), by grid rasterization of cone_A.

    `samples` may be passed (from cone_samples(cone, resolution)) to avoid recomputing.
    Not symmetric in general; with one cone shape for both poses it is, up to grid error.
    """
    if samples is None:
        samples = cone_samples(cone, resolution)
    if len(samples) == 0:
        raise ValueError("cone has no grid samples; resolution too coarse for r_max")
    world = _to_world(samples, np.asarray(pose_a, dtype=np.float64))
    return float(in_cone(world, np.asarray(pose_b, dtype=np.float64), cone).mean())


def shared_fov_fractions(
    poses_a: np.ndarray,
    poses_b: np.ndarray,
    cone: FovCone,
    resolution: float,
) -> np.ndarray:
    """Row-wise shared_fov_fraction for [K, 3] pose arrays. Returns [K]."""
    poses_a = np.asarray(poses_a, dtype=np.float64)
    poses_b = np.asarray(poses_b, dtype=np.float64)
    if poses_a.shape != poses_b.shape or poses_a.ndim != 2 or poses_a.shape[1] != 3:
        raise ValueError(f"expected matching [K, 3] arrays, got {poses_a.shape}, {poses_b.shape}")
    samples = cone_samples(cone, resolution)
    return np.array(
        [shared_fov_fraction(a, b, cone, resolution, samples) for a, b in zip(poses_a, poses_b)]
    )
