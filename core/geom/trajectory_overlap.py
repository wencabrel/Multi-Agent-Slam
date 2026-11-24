"""Phase 1.5 trajectory overlap: keyframes, shared frame alignment, pair metrics.

Design: docs/design/fov_geometry.md, docs/design/multisession_eval_protocol.md,
docs/decisions/0006_phase1_dataset_decisions.md.

Evaluation / experiment selection only. Uses reference trajectories and GPS; must
never be imported from core/descriptors or core/clusters, and nothing here is an
input to the method.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.geom.fov import FovCone, cone_samples, in_cone, shared_fov_fraction, wrap_angle

# WGS84 ellipsoid (NIMA TR8350.2).
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def geodetic_to_ecef(lat_deg, lon_deg, alt_m) -> np.ndarray:
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    n = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * np.sin(lat) ** 2)
    x = (n + alt_m) * np.cos(lat) * np.cos(lon)
    y = (n + alt_m) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - _WGS84_E2) + alt_m) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def geodetic_to_enu(lat_deg, lon_deg, alt_m, lat0_deg, lon0_deg, alt0_m) -> np.ndarray:
    """Exact WGS84 geodetic -> local East-North-Up about (lat0, lon0, alt0). Returns [..., 3]."""
    d = geodetic_to_ecef(lat_deg, lon_deg, alt_m) - geodetic_to_ecef(lat0_deg, lon0_deg, alt0_m)
    la, lo = np.deg2rad(lat0_deg), np.deg2rad(lon0_deg)
    r = np.array(
        [
            [-np.sin(lo), np.cos(lo), 0.0],
            [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
            [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)],
        ]
    )
    return d @ r.T


def yaw_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    """Yaw (rotation about +z) of [..., 4] quaternions in (qx, qy, qz, qw) order."""
    qx, qy, qz, qw = (q[..., i] for i in range(4))
    return np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy**2 + qz**2))


def keyframes_by_distance(xy: np.ndarray, spacing: float) -> np.ndarray:
    """Indices of poses spaced >= `spacing` metres of travel apart (first pose included).
    Distance-based so a stopped vehicle does not inflate overlap fractions."""
    if not spacing > 0.0:
        raise ValueError(f"spacing must be > 0, got {spacing}")
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) == 0:
        return np.zeros(0, dtype=np.int64)
    keep = [0]
    last = xy[0]
    for i in range(1, len(xy)):
        if np.hypot(*(xy[i] - last)) >= spacing:
            keep.append(i)
            last = xy[i]
    return np.asarray(keep, dtype=np.int64)


@dataclass
class Se2Fit:
    rot: np.ndarray  # [2, 2], det +1
    trans: np.ndarray  # [2]
    residuals: np.ndarray  # [K] per-correspondence distance after alignment

    @property
    def theta(self) -> float:
        return float(np.arctan2(self.rot[1, 0], self.rot[0, 0]))

    def apply(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy) @ self.rot.T + self.trans


def fit_se2(src: np.ndarray, dst: np.ndarray) -> Se2Fit:
    """Least-squares rigid 2D transform (no scale, no reflection) with dst ≈ R src + t
    (Kabsch/Umeyama). Requires >= 2 non-coincident correspondences."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 2:
        raise ValueError(f"need matching [K>=2, 2] arrays, got {src.shape}, {dst.shape}")
    ms, md = src.mean(0), dst.mean(0)
    h = (src - ms).T @ (dst - md)
    if np.linalg.norm(h) < 1e-12:
        raise ValueError("degenerate correspondences (all source points coincide)")
    u, _, vt = np.linalg.svd(h)
    dfix = np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T)) or 1.0])
    rot = vt.T @ dfix @ u.T
    trans = md - rot @ ms
    res = np.linalg.norm(src @ rot.T + trans - dst, axis=1)
    return Se2Fit(rot=rot, trans=trans, residuals=res)


def interp_positions(t_query: np.ndarray, t_ref: np.ndarray, xy_ref: np.ndarray, max_gap: float):
    """Linear interpolation of xy_ref at t_query. Returns (xy [Q, 2], valid [Q]).
    A query is invalid outside [t_ref[0], t_ref[-1]] or if the bracketing gap > max_gap."""
    t_ref = np.asarray(t_ref, np.float64)
    if np.any(np.diff(t_ref) <= 0):
        raise ValueError("reference timestamps must be strictly increasing")
    t_query = np.asarray(t_query, np.float64)
    j = np.clip(np.searchsorted(t_ref, t_query), 1, len(t_ref) - 1)
    t0, t1 = t_ref[j - 1], t_ref[j]
    w = ((t_query - t0) / (t1 - t0))[:, None]
    xy = (1.0 - w) * xy_ref[j - 1] + w * xy_ref[j]
    valid = (t_query >= t_ref[0]) & (t_query <= t_ref[-1]) & ((t1 - t0) <= max_gap)
    return xy, valid


def nearest_neighbors(a_xy: np.ndarray, b_xy: np.ndarray, chunk: int = 2048):
    """For each row of a_xy, distance and index of the nearest row of b_xy (brute force,
    chunked; keyframe counts are small). Returns (dist [A], idx [A])."""
    a_xy, b_xy = np.asarray(a_xy, np.float64), np.asarray(b_xy, np.float64)
    if len(b_xy) == 0:
        raise ValueError("b_xy is empty")
    dist = np.empty(len(a_xy))
    idx = np.empty(len(a_xy), dtype=np.int64)
    for s in range(0, len(a_xy), chunk):
        d2 = ((a_xy[s : s + chunk, None, :] - b_xy[None, :, :]) ** 2).sum(-1)
        idx[s : s + chunk] = d2.argmin(1)
        dist[s : s + chunk] = np.sqrt(d2[np.arange(len(d2)), idx[s : s + chunk]])
    return dist, idx


@dataclass
class DirectionalOverlap:
    """Overlap of keyframes of A against keyframes of B (A -> B; not symmetric)."""

    n_keyframes_a: int
    spatial: float  # fraction of A keyframes with a B keyframe within radius
    median_shared_fov: float  # over overlapping A keyframes; nan if none overlap
    nn_dist: np.ndarray = field(repr=False)  # [Ka]
    nn_idx: np.ndarray = field(repr=False)  # [Ka]
    heading_delta: np.ndarray = field(repr=False)  # [Ka], wrapped to [-pi, pi)
    shared_fov: np.ndarray = field(repr=False)  # [Ka]; nan where not overlapping

    def passes(self, min_spatial: float, min_fov: float) -> bool:
        return bool(
            self.spatial >= min_spatial
            and np.isfinite(self.median_shared_fov)
            and self.median_shared_fov >= min_fov
        )


def directional_overlap(
    kf_a: np.ndarray, kf_b: np.ndarray, radius: float, cone: FovCone, resolution: float
) -> DirectionalOverlap:
    """kf_a [Ka, 3], kf_b [Kb, 3] as (x, y, yaw) in one shared frame.

    GUIDELINE Phase 1.5: per keyframe of A, nearest keyframe of B (distance + heading
    delta); shared radar FOV at those nearest points; spatial overlap = fraction of A
    within `radius` of B; median shared FOV over the overlapping A keyframes."""
    kf_a, kf_b = np.asarray(kf_a, np.float64), np.asarray(kf_b, np.float64)
    for name, k in (("kf_a", kf_a), ("kf_b", kf_b)):
        if k.ndim != 2 or k.shape[1] != 3 or len(k) == 0:
            raise ValueError(f"{name} must be non-empty [K, 3], got {k.shape}")
    dist, idx = nearest_neighbors(kf_a[:, :2], kf_b[:, :2])
    heading = wrap_angle(kf_b[idx, 2] - kf_a[:, 2])
    over = dist <= radius
    fov = np.full(len(kf_a), np.nan)
    samples = cone_samples(cone, resolution)
    for i in np.flatnonzero(over):
        fov[i] = shared_fov_fraction(kf_a[i], kf_b[idx[i]], cone, resolution, samples)
    med = float(np.median(fov[over])) if over.any() else float("nan")
    return DirectionalOverlap(
        n_keyframes_a=len(kf_a),
        spatial=float(over.mean()),
        median_shared_fov=med,
        nn_dist=dist,
        nn_idx=idx,
        heading_delta=heading,
        shared_fov=fov,
    )


# --------------------------------------------------------------------------- area coverage
# fov_geometry.md decision 7 (ADR 0007): supplementary metric, upper bound (no occlusion,
# no reflectivity). Never replaces the guideline's nearest-keyframe gate.


@dataclass
class Coverage:
    origin: np.ndarray  # [2] world xy of the lower corner of cell (0, 0)
    resolution: float  # metres per cell
    seen: np.ndarray = field(repr=False)  # [H, W] bool
    view_sum: np.ndarray = field(repr=False)  # [H, W, 2] summed unit viewing directions

    @property
    def area_m2(self) -> float:
        return float(self.seen.sum()) * self.resolution**2


def common_grid(pose_sets: list[np.ndarray], r_max: float, resolution: float):
    """Grid (origin, shape) covering every cone of every pose set."""
    xy = np.vstack([np.asarray(p, np.float64)[:, :2] for p in pose_sets])
    pad = r_max + 4.0 * resolution
    origin = xy.min(0) - pad
    shape = tuple(int(n) for n in np.ceil((xy.max(0) + pad - origin) / resolution))
    return origin, shape


def coverage_grid(
    poses: np.ndarray, cone: FovCone, resolution: float, origin: np.ndarray, shape: tuple
) -> Coverage:
    """Union of FOV cones of `poses` [K, 3] on the given grid, with per-cell summed unit
    viewing direction (sensor -> cell centre); each keyframe counts a cell at most once."""
    poses = np.asarray(poses, np.float64)
    origin = np.asarray(origin, np.float64)
    shape = tuple(int(n) for n in shape)
    seen = np.zeros(shape, bool)
    vsum = np.zeros(shape + (2,), np.float32)
    # Exact rasterization: test every cell centre in the cone's bounding box against the
    # cone (rotating a sample lattice onto the grid would leave aliasing holes).
    n = int(np.ceil(cone.r_max / resolution)) + 1
    off = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij"), -1)
    off = off.reshape(-1, 2)
    for pose in poses:
        base = np.floor((pose[:2] - origin) / resolution).astype(np.int64)
        ij = base + off
        if ij.min() < 0 or np.any(ij >= np.asarray(shape)):
            raise ValueError("cone falls outside the grid; build it with common_grid()")
        centres = (ij + 0.5) * resolution + origin
        inside = in_cone(centres, pose, cone)
        ij, centres = ij[inside], centres[inside]
        seen[ij[:, 0], ij[:, 1]] = True
        d = centres - pose[:2]
        nrm = np.linalg.norm(d, axis=1, keepdims=True)
        d = np.divide(d, nrm, out=np.zeros_like(d), where=nrm > 0)
        vsum[ij[:, 0], ij[:, 1]] += d.astype(np.float32)  # ij unique per pose
    return Coverage(origin=origin, resolution=resolution, seen=seen, view_sum=vsum)


def _view_split(n_a: int, n_both: int, resolution: float, va: np.ndarray, vb: np.ndarray) -> dict:
    """Shared-area fraction and same/opposite/oblique split from summed view vectors
    of the shared cells (va, vb: [n_both, 2])."""
    out = {
        "shared_area": n_both / n_a if n_a else 0.0,
        "shared_area_m2": n_both * resolution**2,
        "same_side": None,
        "opposite_side": None,
        "oblique": None,
    }
    if n_both:
        ua, ub = va.astype(np.float64), vb.astype(np.float64)
        na, nb = np.linalg.norm(ua, axis=1), np.linalg.norm(ub, axis=1)
        ok = (na > 0) & (nb > 0)  # a cell seen symmetrically has no mean direction
        cosang = (ua[ok] * ub[ok]).sum(1) / (na[ok] * nb[ok])
        if len(cosang):
            out["same_side"] = float(np.mean(cosang > 0.5))
            out["opposite_side"] = float(np.mean(cosang < -0.5))
            out["oblique"] = float(np.mean(np.abs(cosang) <= 0.5))
    return out


def shared_coverage(a: Coverage, b: Coverage) -> dict:
    """shared_area = |A ∩ B| / |A|, and how the shared cells were viewed (A vs B mean
    viewing direction cosine c): same side c > 0.5, opposite c < -0.5, else oblique."""
    if (
        a.seen.shape != b.seen.shape
        or not np.allclose(a.origin, b.origin)
        or a.resolution != b.resolution
    ):
        raise ValueError("coverages must share one grid")
    both = a.seen & b.seen
    return _view_split(
        int(a.seen.sum()), int(both.sum()), a.resolution, a.view_sum[both], b.view_sum[both]
    )


@dataclass
class SparseCoverage:
    """Same content as Coverage, stored as sorted flat cell indices (memory ~ observed area)."""

    origin: np.ndarray
    resolution: float
    shape: tuple
    cells: np.ndarray = field(repr=False)  # [C] sorted unique flat indices (row-major)
    view_sum: np.ndarray = field(repr=False)  # [C, 2]

    @property
    def area_m2(self) -> float:
        return float(len(self.cells)) * self.resolution**2


def _reduce(cells: np.ndarray, vx: np.ndarray, vy: np.ndarray):
    u, inv = np.unique(cells, return_inverse=True)
    return u, np.c_[np.bincount(inv, vx, len(u)), np.bincount(inv, vy, len(u))]


def sparse_coverage_grid(
    poses: np.ndarray,
    cone: FovCone,
    resolution: float,
    origin: np.ndarray,
    shape: tuple,
    chunk: int = 128,
) -> SparseCoverage:
    """Sparse equivalent of coverage_grid (same exact cell-centre rasterization)."""
    poses = np.asarray(poses, np.float64)
    origin = np.asarray(origin, np.float64)
    shape = tuple(int(n) for n in shape)
    n = int(np.ceil(cone.r_max / resolution)) + 1
    off = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij"), -1)
    off = off.reshape(-1, 2)
    cells = np.zeros(0, np.int64)
    views = np.zeros((0, 2))
    buf_c, buf_v = [], []
    for k, pose in enumerate(poses):
        base = np.floor((pose[:2] - origin) / resolution).astype(np.int64)
        ij = base + off
        if ij.min() < 0 or np.any(ij >= np.asarray(shape)):
            raise ValueError("cone falls outside the grid; build it with common_grid()")
        centres = (ij + 0.5) * resolution + origin
        inside = in_cone(centres, pose, cone)
        ij, centres = ij[inside], centres[inside]
        d = centres - pose[:2]
        nrm = np.linalg.norm(d, axis=1, keepdims=True)
        d = np.divide(d, nrm, out=np.zeros_like(d), where=nrm > 0)
        buf_c.append(ij[:, 0] * shape[1] + ij[:, 1])
        buf_v.append(d)
        if len(buf_c) == chunk or k == len(poses) - 1:
            c = np.concatenate([cells] + buf_c)
            v = np.concatenate([views] + buf_v)
            cells, views = _reduce(c, v[:, 0], v[:, 1])
            buf_c, buf_v = [], []
    return SparseCoverage(
        origin=origin, resolution=resolution, shape=shape, cells=cells, view_sum=views
    )


def shared_sparse_coverage(a: SparseCoverage, b: SparseCoverage) -> dict:
    """Sparse equivalent of shared_coverage."""
    if a.shape != b.shape or not np.allclose(a.origin, b.origin) or a.resolution != b.resolution:
        raise ValueError("coverages must share one grid")
    _, ia, ib = np.intersect1d(a.cells, b.cells, assume_unique=True, return_indices=True)
    return _view_split(len(a.cells), len(ia), a.resolution, a.view_sum[ia], b.view_sum[ib])
