"""Cluster matching across sessions (Phase 6): descriptor cosine, centroid distance after the relative transform, persistence.

Design: docs/design/cluster_matching.md

Rule fixed by the guideline: a pair matches if (descriptor cosine > COS_MIN) and (centroid distance < DIST_MAX_M after the relative transform) and
(persistence of both > PERSIST_MIN).  The relative transform of a place candidate comes from core.descriptors.place_recognition.verify_bev; its accuracy
(~2-5 m same direction) is looser than DIST_MAX_M, so `refine_transform` re-fits it on the centroids before the gate is applied.  Tier B (opposite
direction) drops the cosine term: descriptors do not match across viewing sides.  No heading, pose or reference information enters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

COS_MIN = 0.7
DIST_MAX_M = 2.0
PERSIST_MIN = 0.4


@dataclass
class ClusterSet:
    xy: np.ndarray  # [N, 2] centroids in the session's keyframe frame
    desc: np.ndarray  # [N, D] L2-normalised descriptors
    persistence: np.ndarray  # [N] appearance count / K


def apply(T: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return xy @ T[:2, :2].T + T[:2, 2]


def refine_transform(
    a_xy: np.ndarray,
    b_xy: np.ndarray,
    T0: np.ndarray,
    trim: float = 4.0,
    iters: int = 20,
    min_pairs: int = 30,
) -> np.ndarray:
    """Trimmed point-to-point ICP of centroids a onto b, started at T0 (3x3 homogeneous).  Uses positions only."""
    tree = cKDTree(b_xy)
    T = T0.copy()
    for _ in range(iters):
        p = apply(T, a_xy)
        d, j = tree.query(p)
        m = d < trim
        if m.sum() < min_pairs:
            return T
        A, B = p[m], b_xy[j[m]]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        dT = np.eye(3)
        dT[:2, :2], dT[:2, 2] = R, cb - R @ ca
        T = dT @ T
    return T


def match_clusters(
    a: ClusterSet,
    b: ClusterSet,
    T_ab: np.ndarray,
    tier: str = "A",
    cos_min: float = COS_MIN,
    dist_max: float = DIST_MAX_M,
    persist_min: float = PERSIST_MIN,
) -> np.ndarray:
    """-> [K, 2] (index in a, index in b), one-to-one, greedy by increasing centroid distance.  tier 'B' ignores the descriptors."""
    ia = np.flatnonzero(a.persistence > persist_min)
    ib = np.flatnonzero(b.persistence > persist_min)
    if not len(ia) or not len(ib):
        return np.zeros((0, 2), np.int64)
    pa = apply(T_ab, a.xy[ia])
    pairs = cKDTree(b.xy[ib]).query_ball_point(pa, dist_max)
    cand = []
    for i, js in enumerate(pairs):
        for j in js:
            if tier == "B" or float(a.desc[ia[i]] @ b.desc[ib[j]]) > cos_min:
                cand.append((float(np.linalg.norm(pa[i] - b.xy[ib[j]])), ia[i], ib[j]))
    used_a, used_b, out = set(), set(), []
    for _, i, j in sorted(cand):
        if i not in used_a and j not in used_b:
            used_a.add(i), used_b.add(j), out.append((i, j))
    return np.array(out, np.int64).reshape(-1, 2)
