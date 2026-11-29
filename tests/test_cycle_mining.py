"""core/descriptors/cycle_mining.py (docs/design/cycle_mining.md, ADR 0011 D3/D4/D6).

All tests are self-contained synthetics; no cache, no GT.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

from core.descriptors.cycle_mining import (
    CyclePair,
    TripletSet,
    add_hard_negatives,
    mine_cycle_pairs,
)


# ---------------------------------------------------------------------------- helpers
def _se3(yaw: float = 0.0, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = (x, y, z)
    return T


class _Cluster:
    """Minimal stand-in for core.clusters.persistent.PersistentCluster.

    cycle_mining reads only .centroid; other fields are not exercised in the mining test.
    """

    def __init__(self, centroid: np.ndarray) -> None:
        self.centroid = np.asarray(centroid, float)
        self.persistence = 1.0
        self.n_points = 100
        self.members = np.arange(100)


def _world_cluster_in_frame(c_world: np.ndarray, pose_kf: np.ndarray) -> _Cluster:
    """World-frame centroid transformed into keyframe-local frame for the module input."""
    inv = np.linalg.inv(pose_kf)
    return _Cluster(inv[:3, :3] @ c_world + inv[:3, 3])


def _points_in_frame(pts_world: np.ndarray, pose_kf: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(pose_kf)
    return pts_world @ inv[:3, :3].T + inv[:3, 3]


# ---------------------------------------------------------------------------- data
def _toy_session(n_kf: int = 6, step_m: float = 10.0, seed: int = 0):
    """Straight-line session, n_kf keyframes, step_m apart in +x, identity rotation.

    World clusters: two static anchors at (50, 5, 0) and (50, -5, 0).  Returns keyframe
    poses, per-keyframe clusters (in each keyframe's frame), and per-keyframe accumulated
    points (small clouds around the two cluster world positions, perturbed per keyframe).
    """
    rng = np.random.default_rng(seed)
    poses = np.stack([_se3(x=i * step_m) for i in range(n_kf)])
    world_centroids = np.array([[50.0, 5.0, 0.0], [50.0, -5.0, 0.0]])
    clusters_by_kf: list[list[_Cluster]] = [
        [_world_cluster_in_frame(c, poses[i]) for c in world_centroids] for i in range(n_kf)
    ]
    # Accumulated points around each world centroid, 50 pts each, small noise.
    points_world = np.concatenate([c + rng.normal(0, 0.3, (50, 3)) for c in world_centroids])
    points_by_kf = [_points_in_frame(points_world, poses[i]) for i in range(n_kf)]
    return poses, clusters_by_kf, points_by_kf


# ---------------------------------------------------------------------------- 1. exact chain
def test_mining_keeps_all_pairs_on_an_exact_chain():
    poses, clusters, points = _toy_session()
    pairs = mine_cycle_pairs(clusters, points, poses, deltas=(3,))
    # 6 keyframes, delta = 3: anchors 0, 1, 2 -> 3 anchor keyframes, 2 clusters each = 6 pairs
    assert len(pairs) == 6, [(p.anchor_kf, p.anchor, p.positive) for p in pairs]
    for p in pairs:
        assert p.positive_kf == p.anchor_kf + 3
        assert p.delta == 3
    assert {(p.anchor_kf, p.anchor, p.positive) for p in pairs} == {
        (0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1), (2, 0, 0), (2, 1, 1)
    }


# ---------------------------------------------------------------------------- 2. centroid gate
def test_centroid_tol_rejects_moved_clusters():
    poses, clusters, points = _toy_session()
    # Shift one of t+delta's clusters by 1.5 m in that keyframe's frame, in the direction
    # away from the anchor so the match is unambiguous.
    kf_t_plus = 3
    clusters[kf_t_plus][0] = _Cluster(clusters[kf_t_plus][0].centroid + np.array([1.5, 0, 0]))
    pairs = mine_cycle_pairs(clusters, points, poses, deltas=(3,))
    # anchor keyframe 0: cluster 0 is dropped (distance > 1 m), cluster 1 survives
    anchors_0 = {p.anchor for p in pairs if p.anchor_kf == 0}
    assert anchors_0 == {1}


# ---------------------------------------------------------------------------- 3. residual gate
def test_residual_tol_rejects_corrupted_chain():
    poses, clusters, points = _toy_session()
    # Corrupt the chain by 0.7 m at one hop: break pose[3] in +y, so T_chain(0 -> 3) and
    # T_reg(0 -> 3) (which realigns to the geometry) will disagree by about 0.7 m.
    poses[3, :3, 3] += np.array([0.0, 0.7, 0.0])
    pairs = mine_cycle_pairs(clusters, points, poses, deltas=(3,))
    # anchor keyframe 0 -> keyframe 3: whole pair (both clusters) dropped by the residual gate
    assert not any(p.anchor_kf == 0 and p.positive_kf == 3 for p in pairs)


# ---------------------------------------------------------------------------- 4. hard negatives
def test_hard_negative_selection_from_a_descriptor_table():
    # 4 keyframes with 4 clusters each.  One positive pair (kf=0 cluster=0 <-> kf=1 cluster=0).
    pairs = [CyclePair(anchor_kf=0, anchor=0, positive_kf=1, positive=0, delta=1,
                      anchor_centroid_world=np.array([0.0, 0.0, 0.0]),
                      cluster_centroids_world_by_kf=[
                          np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [100.0, 0.0, 0.0]]),
                          np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [100.0, 0.0, 0.0]]),
                      ])]
    # Descriptors in kf 0 (4 clusters, 2-d, unit-norm).  Anchor is cluster 0.  Set the
    # similarities so the hardest OVERALL non-anchor cluster is a near one (not far), to
    # distinguish the two negative slots:
    #   cluster 0 (anchor):     [1, 0]
    #   cluster 1 (near, 1m):   [0.98, 0.199]   -> sim 0.98  (hardest same-frame)
    #   cluster 2 (near, 2m):   [0.6, 0.8]       -> sim 0.60
    #   cluster 3 (far, 100m):  [0.80, 0.600]    -> sim 0.80  (hardest > 50m)
    descs = {
        0: np.array([[1.0, 0.0], [0.98, 0.199], [0.6, 0.8], [0.80, 0.600]]),
    }
    def descriptors_fn(kf: int, cluster_idx: int) -> np.ndarray:
        return descs[kf][cluster_idx]
    ts = add_hard_negatives(pairs, descriptors_fn, far_m=50.0)
    assert ts.neg_same_frame.tolist() == [1]
    assert ts.neg_far.tolist() == [3]


# ---------------------------------------------------------------------------- 5. no-GT grep
def test_no_gt_tokens_in_source():
    """Mirror .github/workflows/no_gt_leakage.yaml: no gt_pose | gt_overlap | ground_truth | GT."""
    src = (Path(__file__).resolve().parents[1] / "core" / "descriptors" / "cycle_mining.py").read_text()
    pattern = re.compile(r"\b(gt_pose|gt_overlap|ground_truth|GT)\b")
    m = pattern.search(src)
    assert m is None, f"forbidden token {m.group(0)!r} in cycle_mining.py at offset {m.start()}"
