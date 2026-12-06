"""Geometric verification of a place candidate by RANSAC on persistent-cluster centroids (Phase 5, step 5.5).

Design: docs/design/cluster_descriptor.md

Inputs are the 2-D centroids of the persistent clusters of two windows (each in its own keyframe frame) and a descriptor similarity matrix between
them.  Putative correspondences = mutual nearest neighbours of the similarity.  A rigid 2-D transform (rotation + translation, no reflection, no scale)
is hypothesised from 2 correspondences; its support = number of correspondences whose transformed query centroid lies within `tau` of the matched
database centroid.  The score is the best support.  No heading, pose or reference information enters.
"""

from __future__ import annotations

import numpy as np

TAU_M = 2.0
ITERS = 500


def mutual_matches(sim: np.ndarray) -> np.ndarray:
    """[K, 2] index pairs (query, database) that are each other's best match under `sim` [N, M]."""
    if sim.size == 0:
        return np.zeros((0, 2), np.int64)
    a, b = sim.argmax(1), sim.argmax(0)
    q = np.flatnonzero(b[a] == np.arange(len(a)))
    return np.stack([q, a[q]], 1)


def verify(
    q_xy: np.ndarray,
    db_xy: np.ndarray,
    sim: np.ndarray,
    tau: float = TAU_M,
    iters: int = ITERS,
    seed: int = 0,
) -> tuple[int, np.ndarray]:
    """-> (number of inlier correspondences of the best rigid transform, 3x3 homogeneous transform query -> database)."""
    return verify_matches(q_xy, db_xy, mutual_matches(sim), tau, iters, seed)


def verify_matches(
    q_xy: np.ndarray,
    db_xy: np.ndarray,
    m: np.ndarray,
    tau: float = TAU_M,
    iters: int = ITERS,
    seed: int = 0,
) -> tuple[int, np.ndarray]:
    """RANSAC on given putative correspondences m [K, 2] (query index, database index)."""
    T = np.eye(3)
    if len(m) < 2:
        return 0, T
    P, Q = q_xy[m[:, 0]], db_xy[m[:, 1]]
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(m), iters)
    j = rng.integers(0, len(m), iters)
    ok = i != j
    i, j = i[ok], j[ok]
    dp, dq = P[j] - P[i], Q[j] - Q[i]
    ok = np.abs(np.linalg.norm(dp, axis=1) - np.linalg.norm(dq, axis=1)) < 2 * tau
    ok &= np.linalg.norm(dp, axis=1) > 4 * tau  # a short baseline gives an ill-conditioned rotation
    i, j, dp, dq = i[ok], j[ok], dp[ok], dq[ok]
    if not len(i):
        return 0, T
    th = np.arctan2(dq[:, 1], dq[:, 0]) - np.arctan2(dp[:, 1], dp[:, 0])
    c, s = np.cos(th), np.sin(th)
    R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # [H, 2, 2]
    t = (Q[i] + Q[j]) / 2 - np.einsum("hab,hb->ha", R, (P[i] + P[j]) / 2)
    err = np.linalg.norm(np.einsum("hab,nb->hna", R, P) + t[:, None] - Q[None], axis=-1)
    n_in = (err < tau).sum(1)
    h = int(n_in.argmax())
    T[:2, :2], T[:2, 2] = R[h], t[h]
    return int(n_in[h]), T


# ---- descriptor-free verification: rotation scan + FFT cross-correlation of the centroid maps (viewing-side invariant) ----
GRID = 256
CELL_M = 1.0
SIGMA_M = 0.75
ROT_STEP_DEG = 2.0
MAX_SHIFT_M = 50.0  # translation search radius (the candidates are already within ~50 m)


def _raster(xy, th, device):
    """[n_rot, GRID, GRID] blurred centroid occupancy of xy rotated by each angle th (rad); origin at the grid centre."""
    import torch

    c, s = torch.cos(th), torch.sin(th)
    x = c[:, None] * xy[None, :, 0] - s[:, None] * xy[None, :, 1]
    y = s[:, None] * xy[None, :, 0] + c[:, None] * xy[None, :, 1]
    ix = (x / CELL_M).round().long() + GRID // 2
    iy = (y / CELL_M).round().long() + GRID // 2
    ok = (ix >= 0) & (ix < GRID) & (iy >= 0) & (iy < GRID)
    g = torch.zeros(len(th), GRID * GRID, device=device)
    r = torch.arange(len(th), device=device)[:, None].expand_as(ix)
    g.index_put_(
        (r[ok], (ix * GRID + iy)[ok]), torch.ones(int(ok.sum()), device=device), accumulate=True
    )
    return _blur(g.view(len(th), GRID, GRID))


def _blur(g):
    import torch

    k = torch.fft.fftfreq(GRID, d=CELL_M, device=g.device)
    h = torch.exp(-2 * (np.pi * SIGMA_M) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    return torch.fft.irfft2(torch.fft.rfft2(g) * h[:, : GRID // 2 + 1], s=(GRID, GRID))


def verify_bev(
    q_xy: np.ndarray, db_xy: np.ndarray, device: str = "cuda"
) -> tuple[float, np.ndarray]:
    """-> (normalised correlation peak in [0, 1], 3x3 transform query -> database), descriptors not used.

    The query centroids are rotated through all angles in steps of ROT_STEP_DEG; each rotated map is cross-correlated with the database map by FFT.
    """
    import torch

    if len(q_xy) < 3 or len(db_xy) < 3:
        return 0.0, np.eye(3)
    th = torch.arange(0, 2 * np.pi, np.radians(ROT_STEP_DEG), device=device)
    q = _raster(torch.as_tensor(q_xy, dtype=torch.float32, device=device), th, device)
    d = _raster(
        torch.as_tensor(db_xy, dtype=torch.float32, device=device),
        torch.zeros(1, device=device),
        device,
    )[0]
    cc = torch.fft.irfft2(
        torch.fft.rfft2(d)[None] * torch.fft.rfft2(q).conj(), s=(GRID, GRID)
    )  # cc[r, a, b] = sum_x d[x + (a, b)] q_r[x]
    norm = (q.flatten(1).norm(dim=1) * d.norm()).clamp_min(1e-9)
    cc = cc / norm[:, None, None]
    f = torch.fft.fftfreq(GRID, d=1.0 / GRID, device=device) * CELL_M
    cc = cc.masked_fill((f[:, None] ** 2 + f[None, :] ** 2 > MAX_SHIFT_M**2)[None], -1.0)
    best = int(cc.flatten().argmax())
    r, a, b = best // (GRID * GRID), (best // GRID) % GRID, best % GRID
    a, b = (a - GRID if a > GRID // 2 else a), (b - GRID if b > GRID // 2 else b)
    T = np.eye(3)
    ang = float(th[r])
    T[:2, :2] = [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
    T[:2, 2] = [a * CELL_M, b * CELL_M]
    return float(cc.flatten()[best]), T
