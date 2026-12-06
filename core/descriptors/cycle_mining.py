"""Step 5.3: self-supervised positive mining from odometry (zero reference).

Design: docs/design/cycle_mining.md (open questions resolved by ADR 0011 D3/D4/D6).
Residual gate removed by ADR 0015 (2026-11-29): measured on NTU loop3, icp_pose
cannot verify the chain at the deltas the guideline requires (30-200 m); it
collapses toward identity on sparse radar at > 5 m displacement, so the "two
independent estimates" the ADR 0011 D4 check assumed are not available. The
RIO-chain pose is kept and the centroid-match gate is the sole geometric filter.

Mines (anchor, positive, negatives) triples for triplet training (step 5.4)
WITHOUT any reference-pose supervision. Within one session, for each anchor
keyframe t and each delta in {3, 5, 10, 20} keyframes:

  * compose the odometry chain T_chain = inv(poses[t+delta]) @ poses[t]
    (maps kfs[t]'s frame into kfs[t+delta]'s frame);
  * apply T_chain to the anchor keyframe's persistent-cluster centroids and
    keep each anchor cluster whose nearest cluster in t+delta is within 1 m
    AND whose second-nearest cluster is beyond 1 m (an unambiguous match).

Hard negatives (second pass, per epoch) come from the current descriptor table:

  * neg_same_frame: non-anchor cluster in t with the highest cosine similarity
    to the anchor;
  * neg_far: cluster in t with world-frame distance > 50 m from the anchor,
    with the highest cosine similarity.

No read of any pose source other than the odometry handed in; the forbidden
tokens of .github/workflows/no_gt_leakage.yaml do not appear in this file,
per docs/design/cycle_mining.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

DELTAS_DEFAULT = (3, 5, 10, 20)
CENTROID_TOL_M = 1.0  # GUIDELINE Step 5.3
FAR_NEG_M = 50.0  # GUIDELINE Step 5.3


@dataclass
class CyclePair:
    """One geometric (anchor, positive) match; negatives are added later."""

    anchor_kf: int
    anchor: int  # cluster index within anchor_kf
    positive_kf: int
    positive: int  # cluster index within positive_kf
    delta: int
    anchor_centroid_world: np.ndarray  # [3], session frame
    cluster_centroids_world_by_kf: list[np.ndarray]  # [K][L_kf, 3], session frame


@dataclass
class TripletSet:
    anchor_kf: np.ndarray  # [M] int
    anchor: np.ndarray  # [M] cluster index within anchor_kf
    positive_kf: np.ndarray  # [M] int
    positive: np.ndarray  # [M] cluster index within positive_kf
    delta: np.ndarray  # [M] in keyframes
    neg_same_frame: np.ndarray  # [M] cluster index in anchor_kf, or -1 if none
    neg_far: np.ndarray  # [M] cluster index in anchor_kf, or -1 if none


# ---------------------------------------------------------------------------- utils
def _as_np(T: np.ndarray | torch.Tensor) -> np.ndarray:
    return T.detach().cpu().numpy() if isinstance(T, torch.Tensor) else np.asarray(T, float)


def _match_within(a_pts: np.ndarray, b_pts: np.ndarray, tol: float) -> np.ndarray:
    """For each row of a_pts, index of the single row of b_pts within tol (unambiguous), or -1.

    Unambiguous = nearest within tol AND second-nearest beyond tol.  Degenerate singleton b
    (one candidate) is accepted when it is within tol.
    """
    if len(a_pts) == 0 or len(b_pts) == 0:
        return np.full(len(a_pts), -1, int)
    d = np.linalg.norm(a_pts[:, None, :] - b_pts[None, :, :], axis=-1)  # [A, B]
    order = np.argsort(d, axis=1)
    out = np.full(len(a_pts), -1, int)
    for i in range(len(a_pts)):
        j0 = int(order[i, 0])
        if d[i, j0] > tol:
            continue
        if d.shape[1] == 1 or d[i, int(order[i, 1])] > tol:
            out[i] = j0
    return out


# ---------------------------------------------------------------------------- mining
def mine_cycle_pairs(
    clusters_by_kf: Sequence[Sequence],
    poses: np.ndarray | torch.Tensor,
    deltas: Sequence[int] = DELTAS_DEFAULT,
    centroid_tol_m: float = CENTROID_TOL_M,
) -> list[CyclePair]:
    """Geometric mining: pairs of persistent clusters that survive the centroid-match gate.

    clusters_by_kf[k] is the list of persistent clusters of keyframe k; each item must expose
    a .centroid attribute (np.ndarray [3], in that keyframe's own frame).
    poses[k] maps keyframe k into the session frame (odometry chain).
    """
    poses = _as_np(poses)
    n = len(poses)
    if len(clusters_by_kf) != n:
        raise ValueError("clusters_by_kf and poses must have the same length")

    # Cache keyframe-local centroids and their session-frame world counterparts once.
    centroids_local = [
        np.stack([c.centroid for c in ck]) if len(ck) else np.zeros((0, 3)) for ck in clusters_by_kf
    ]
    centroids_world = [
        (cl @ poses[k][:3, :3].T + poses[k][:3, 3]) for k, cl in enumerate(centroids_local)
    ]

    out: list[CyclePair] = []
    for t in range(n):
        if not len(clusters_by_kf[t]):
            continue
        for delta in deltas:
            u = t + delta
            if u >= n or not len(clusters_by_kf[u]):
                continue
            T_chain = np.linalg.inv(poses[u]) @ poses[t]
            a_in_u = centroids_local[t] @ T_chain[:3, :3].T + T_chain[:3, 3]
            matches = _match_within(a_in_u, centroids_local[u], centroid_tol_m)
            for ai, pj in enumerate(matches):
                if pj < 0:
                    continue
                out.append(
                    CyclePair(
                        anchor_kf=int(t),
                        anchor=int(ai),
                        positive_kf=int(u),
                        positive=int(pj),
                        delta=int(delta),
                        anchor_centroid_world=centroids_world[t][ai],
                        cluster_centroids_world_by_kf=centroids_world,
                    )
                )
    return out


# ---------------------------------------------------------------------------- hard negatives
def add_hard_negatives(
    pairs: Sequence[CyclePair],
    descriptors_fn: Callable[[int, int], np.ndarray],
    far_m: float = FAR_NEG_M,
) -> TripletSet:
    """Second pass, re-run per epoch: for each pair, pick two hardest negatives using the
    caller-supplied descriptors (cosine similarity).  Returns -1 for a negative slot if no
    candidate exists (e.g. only one cluster in the keyframe, or no cluster > far_m away).
    """
    M = len(pairs)
    a_kf = np.array([p.anchor_kf for p in pairs], int)
    a = np.array([p.anchor for p in pairs], int)
    p_kf = np.array([p.positive_kf for p in pairs], int)
    p = np.array([p.positive for p in pairs], int)
    dlt = np.array([p.delta for p in pairs], int)
    nsf = np.full(M, -1, int)
    nfr = np.full(M, -1, int)
    cache: dict[int, np.ndarray] = {}

    def _desc_matrix(kf: int, n_cl: int) -> np.ndarray:
        if kf not in cache:
            cache[kf] = np.stack([np.asarray(descriptors_fn(kf, j), float) for j in range(n_cl)])
        return cache[kf]

    for m, pair in enumerate(pairs):
        kf = pair.anchor_kf
        n_cl = len(pair.cluster_centroids_world_by_kf[kf])
        if n_cl == 0:
            continue
        D = _desc_matrix(kf, n_cl)
        nrm = np.linalg.norm(D, axis=1, keepdims=True).clip(1e-12)
        Dn = D / nrm
        q = Dn[pair.anchor]
        sim = Dn @ q
        mask = np.ones(n_cl, bool)
        mask[pair.anchor] = False
        if mask.any():
            nsf[m] = int(np.flatnonzero(mask)[sim[mask].argmax()])
        centroids_w = pair.cluster_centroids_world_by_kf[kf]
        dists = np.linalg.norm(centroids_w - pair.anchor_centroid_world[None, :], axis=1)
        far = dists > far_m
        if far.any():
            nfr[m] = int(np.flatnonzero(far)[sim[far].argmax()])
    return TripletSet(
        anchor_kf=a_kf,
        anchor=a,
        positive_kf=p_kf,
        positive=p,
        delta=dlt,
        neg_same_frame=nsf,
        neg_far=nfr,
    )
