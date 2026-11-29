"""Step 5.3: self-supervised positive mining from odometry cycle consistency.

Design: docs/design/cycle_mining.md (open questions resolved by ADR 0011 D3/D4/D6).

Mines (anchor, positive, negatives) triples for triplet training (step 5.4) WITHOUT any
reference-pose supervision. Within one session, for each anchor keyframe t and each
delta in {3, 5, 10, 20} keyframes:

  * compose the odometry chain T_chain = inv(poses[t+delta]) @ poses[t] (maps t -> t+delta);
  * run one ICP (core.radar.losses.icp_pose, 10 iterations) from this initialisation on the
    accumulated point clouds of the two keyframes, giving T_reg;
  * residual = translation norm of inv(T_chain) @ T_reg  (ADR 0011 D4);
  * if residual > 0.5 m, the whole (t, t+delta) pair is rejected;
  * else, apply T_reg to the anchor keyframe's persistent-cluster centroids and keep each
    anchor cluster whose nearest cluster in t+delta is within 1 m (also <= 1 m to any other
    cluster is ambiguous and dropped).

Hard negatives (second pass, per epoch) come from the current descriptor table:

  * neg_same_frame: non-anchor cluster in t with the highest cosine similarity to the anchor;
  * neg_far:        cluster in t with world-frame distance > 50 m from the anchor, with
                    the highest cosine similarity.

No read of any pose source other than the odometry handed in; the forbidden tokens of
.github/workflows/no_gt_leakage.yaml do not appear in this file, per docs/design/cycle_mining.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import torch

from core.radar.losses import icp_pose

DELTAS_DEFAULT = (3, 5, 10, 20)
CENTROID_TOL_M = 1.0   # GUIDELINE Step 5.3
RESIDUAL_TOL_M = 0.5   # GUIDELINE Step 5.3
FAR_NEG_M = 50.0       # GUIDELINE Step 5.3
ICP_ITERS = 10


@dataclass
class CyclePair:
    """One geometric (anchor, positive) match; negatives are added later."""

    anchor_kf: int
    anchor: int                # cluster index within anchor_kf
    positive_kf: int
    positive: int              # cluster index within positive_kf
    delta: int
    anchor_centroid_world: np.ndarray                  # [3], session frame
    cluster_centroids_world_by_kf: list[np.ndarray]    # [K][L_kf, 3], session frame
    # cluster_centroids_world_by_kf is kept so add_hard_negatives can select the > 50 m
    # negative without re-transforming centroids.


@dataclass
class TripletSet:
    anchor_kf: np.ndarray       # [M] int
    anchor: np.ndarray          # [M] cluster index within anchor_kf
    positive_kf: np.ndarray     # [M] int
    positive: np.ndarray        # [M] cluster index within positive_kf
    delta: np.ndarray           # [M] in keyframes
    neg_same_frame: np.ndarray  # [M] cluster index in anchor_kf, or -1 if none
    neg_far: np.ndarray         # [M] cluster index in anchor_kf, or -1 if none


# ---------------------------------------------------------------------------- utils
def _as_np(T: np.ndarray | torch.Tensor) -> np.ndarray:
    return T.detach().cpu().numpy() if isinstance(T, torch.Tensor) else np.asarray(T, float)


def _tensor_b1(x: np.ndarray, dev: torch.device) -> torch.Tensor:
    """[n, 3] -> [1, n, 3] float32 on dev."""
    return torch.as_tensor(np.asarray(x, np.float32), device=dev).unsqueeze(0)


def _one_icp(src: np.ndarray, tgt: np.ndarray, R0: np.ndarray, t0: np.ndarray,
             dev: torch.device) -> tuple[np.ndarray, np.ndarray]:
    ps = _tensor_b1(src, dev)
    pt = _tensor_b1(tgt, dev)
    vs = torch.ones(1, ps.shape[1], dtype=torch.bool, device=dev)
    vt = torch.ones(1, pt.shape[1], dtype=torch.bool, device=dev)
    Rt = torch.as_tensor(R0.astype(np.float32), device=dev).unsqueeze(0)
    tt = torch.as_tensor(t0.astype(np.float32), device=dev).unsqueeze(0)
    R, t = icp_pose(ps, pt, vs, vt, w_learn=None, iters=ICP_ITERS, R=Rt, t=tt)
    return R[0].detach().cpu().numpy(), t[0].detach().cpu().numpy()


def _match_within(a_pts: np.ndarray, b_pts: np.ndarray, tol: float) -> np.ndarray:
    """For each row of a_pts, index of the single row of b_pts within tol (unambiguous), or -1."""
    if len(a_pts) == 0 or len(b_pts) == 0:
        return np.full(len(a_pts), -1, int)
    d = np.linalg.norm(a_pts[:, None, :] - b_pts[None, :, :], axis=-1)  # [A, B]
    order = np.argsort(d, axis=1)
    out = np.full(len(a_pts), -1, int)
    for i, (j0, j1) in enumerate(zip(order[:, 0], order[:, 1] if d.shape[1] > 1 else order[:, 0])):
        if d[i, j0] <= tol and (d.shape[1] == 1 or d[i, j1] > tol):
            out[i] = int(j0)
    return out


# ---------------------------------------------------------------------------- main mining
def mine_cycle_pairs(
    clusters_by_kf: Sequence[Sequence],
    points_by_kf: Sequence[np.ndarray],
    poses: np.ndarray | torch.Tensor,
    deltas: Sequence[int] = DELTAS_DEFAULT,
    centroid_tol_m: float = CENTROID_TOL_M,
    residual_tol_m: float = RESIDUAL_TOL_M,
    device: str | torch.device = "cpu",
) -> list[CyclePair]:
    """Geometric mining: pairs of persistent clusters that survive the two 5.3 gates.

    clusters_by_kf[k] is the list of persistent clusters of keyframe k; each item must expose
    a .centroid attribute (np.ndarray [3], in that keyframe's own frame).
    points_by_kf[k] is the keyframe-local accumulated point cloud used by ICP, shape [n_k, 3]
    or [n_k, >=3] (only xyz is used).
    poses[k] maps keyframe k into the session frame (odometry chain).
    """
    poses = _as_np(poses)
    n = len(poses)
    if len(clusters_by_kf) != n or len(points_by_kf) != n:
        raise ValueError("clusters_by_kf, points_by_kf and poses must have the same length")
    dev = torch.device(device)

    # Cache the world-frame centroids of every keyframe once.
    centroids_local = [np.stack([c.centroid for c in ck]) if len(ck) else np.zeros((0, 3)) for ck in clusters_by_kf]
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
            # chain pose, then an ICP from it
            T_chain = np.linalg.inv(poses[u]) @ poses[t]
            if len(points_by_kf[t]) < 4 or len(points_by_kf[u]) < 4:
                continue
            R_reg, t_reg = _one_icp(np.asarray(points_by_kf[t])[:, :3],
                                    np.asarray(points_by_kf[u])[:, :3],
                                    T_chain[:3, :3], T_chain[:3, 3], dev)
            T_reg = np.eye(4); T_reg[:3, :3] = R_reg; T_reg[:3, 3] = t_reg
            resid = np.linalg.norm((np.linalg.inv(T_chain) @ T_reg)[:3, 3])
            if resid > residual_tol_m:
                continue
            # anchor clusters in u's frame via T_reg
            a_in_u = centroids_local[t] @ T_reg[:3, :3].T + T_reg[:3, 3]
            matches = _match_within(a_in_u, centroids_local[u], centroid_tol_m)
            for ai, pj in enumerate(matches):
                if pj < 0:
                    continue
                out.append(CyclePair(
                    anchor_kf=int(t), anchor=int(ai),
                    positive_kf=int(u), positive=int(pj),
                    delta=int(delta),
                    anchor_centroid_world=centroids_world[t][ai],
                    cluster_centroids_world_by_kf=centroids_world,
                ))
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
    # Cache per-keyframe descriptor table lazily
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
        # unit-norm safety
        n = np.linalg.norm(D, axis=1, keepdims=True).clip(1e-12)
        Dn = D / n
        q = Dn[pair.anchor]
        sim = Dn @ q
        # neg_same_frame: hardest other cluster in the same keyframe
        mask = np.ones(n_cl, bool); mask[pair.anchor] = False
        if mask.any():
            nsf[m] = int(np.flatnonzero(mask)[sim[mask].argmax()])
        # neg_far: hardest cluster > far_m from the anchor (world frame)
        centroids_w = pair.cluster_centroids_world_by_kf[kf]
        dists = np.linalg.norm(centroids_w - pair.anchor_centroid_world[None, :], axis=1)
        far = (dists > far_m)
        if far.any():
            nfr[m] = int(np.flatnonzero(far)[sim[far].argmax()])
    return TripletSet(anchor_kf=a_kf, anchor=a, positive_kf=p_kf, positive=p, delta=dlt,
                      neg_same_frame=nsf, neg_far=nfr)
