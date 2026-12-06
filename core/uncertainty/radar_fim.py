"""Radar Fisher information of a cluster (Phase 7 / contribution (4)); design: docs/design/radar_fim.md.

Per point the measurement is range r and the two cross-range directions; the noise is sigma_r along the line of sight and sigma_t across it, and both depend on the point's RCS (the
power column): the values come from experiments/phase7/map_fusion/scripts/fim_calibration.py (repeat-pass scatter of static points, no datasheet value invented).  The point information is
F_p = diag(1/sigma_r^2, 1/sigma_t^2, 1/sigma_t^2) in the (range, azimuth, elevation) basis; in the sensor frame, Sigma_p = U diag(sigma^2) U^T with U the (range, azimuth, elevation) unit vectors.
The cluster centroid is the plain mean of its points, so its covariance is (1/N^2) sum_p Sigma_p; the information is its inverse, scaled by the persistence (appearance count / K): a cluster seen in
more keyframes counts for more.  `floor_m` keeps a cluster with few points from reporting an unrealistically small covariance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadarNoise:
    """sigma (m) per RCS bin: edges has len(bins) + 1 entries; a point's bin is found on its RCS value; sigma_r along, sigma_t across the line of sight"""

    rcs_edges: tuple = (-np.inf, 18.8, 24.8, np.inf)
    sigma_r: tuple = (0.144, 0.104, 0.057)
    sigma_t: tuple = (0.185, 0.146, 0.091)
    floor_m: float = 0.05

    def at(self, rcs: np.ndarray):
        b = np.clip(
            np.searchsorted(np.asarray(self.rcs_edges[1:-1]), rcs, side="right"),
            0,
            len(self.sigma_r) - 1,
        )
        return np.asarray(self.sigma_r)[b], np.asarray(self.sigma_t)[b]


UNIFORM = RadarNoise(sigma_r=(0.1, 0.1, 0.1), sigma_t=(0.1, 0.1, 0.1))


def point_covariances(
    xyz: np.ndarray, rcs: np.ndarray, noise: RadarNoise = RadarNoise()
) -> np.ndarray:
    """[N, 3, 3] sensor-frame covariance of every point: line-of-sight noise sigma_r, cross noise sigma_t (RCS dependent)"""
    r = np.linalg.norm(xyz, axis=1, keepdims=True)
    u = xyz / np.maximum(r, 1e-9)
    az = np.stack([-u[:, 1], u[:, 0], np.zeros(len(u))], 1)
    az /= np.maximum(np.linalg.norm(az, axis=1, keepdims=True), 1e-9)
    el = np.cross(u, az)
    sr, st = noise.at(rcs)
    return (sr**2)[:, None, None] * u[:, :, None] * u[:, None, :] + (st**2)[:, None, None] * (
        az[:, :, None] * az[:, None, :] + el[:, :, None] * el[:, None, :]
    )


def cluster_covariance(
    point_cov_world: np.ndarray, persistence: float = 1.0, noise: RadarNoise = RadarNoise()
) -> np.ndarray:
    """[3, 3] covariance of the centroid of N points with independent noise (world-frame point covariances), divided by the persistence, with a floor"""
    n = len(point_cov_world)
    cov = point_cov_world.sum(0) / (n * n) / max(persistence, 1e-6)
    return cov + np.eye(3) * noise.floor_m**2


def information(cov: np.ndarray) -> np.ndarray:
    return np.linalg.inv(cov)
