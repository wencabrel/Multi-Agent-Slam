"""One session's node in the multi-session exchange (Phase 6): the pipeline stages behind the wire format of core.comm.payload.

Design: docs/design/cluster_fusion.md

Per keyframe a node broadcasts its odometry pose, a ring descriptor and M positions (pack_broadcast).  A node that receives the broadcasts of another session assembles that
session's multi-keyframe window from them (it needs the poses), retrieves candidates among its own keyframes by ring distance, registers each candidate by geometry only
(verify_bev + refine_transform), accepts the best one when the correlation contrast and the agreement of the 5 best candidates are high enough (no reference, no
heading input) and answers with one EDGE message.  `fuse_sessions` is the consolidation: consensus placement and the robust drift-field fusion of the sessions' odometry
with the received edges.  SE(2): (x, y, yaw) per keyframe.
"""

from __future__ import annotations

import numpy as np

from core.comm.payload import pack_broadcast, pack_edge, unpack_broadcast, unpack_edge
from core.consensus.central_field import optimise_fields
from core.consensus.placement import place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import relative
from core.descriptors.place_recognition import verify_bev
from core.fusion.cluster_matching import refine_transform

OFFSETS = (-3, -2, -1, 0, 1, 2, 3)  # window = keyframes i + STEP * o
STEP = 5
K_CAND, N_BEST, AGREE_M = 30, 5, 10.0
ODO_SIGMA, INTER_SIGMA = (0.141, np.radians(0.578)), (1.39, np.radians(0.91))


def ring_descriptor(w: np.ndarray, n: int = 10, width: float = 10.0) -> np.ndarray:
    """heading-invariant ring histogram (log1p counts) of 2-D positions."""
    b = np.minimum((np.hypot(w[:, 0], w[:, 1]) / width).astype(int), n - 1)
    return np.log1p(np.bincount(b, minlength=n)[:n].astype(float))


def carry(xy_j: np.ndarray, pose_j: np.ndarray, pose_i: np.ndarray) -> np.ndarray:
    """positions given in keyframe j's frame -> keyframe i's frame (SE(2) poses in a common odometry frame)."""
    cj, sj = np.cos(pose_j[2]), np.sin(pose_j[2])
    w = np.stack(
        [
            cj * xy_j[:, 0] - sj * xy_j[:, 1] + pose_j[0],
            sj * xy_j[:, 0] + cj * xy_j[:, 1] + pose_j[1],
        ],
        1,
    )
    ci, si = np.cos(pose_i[2]), np.sin(pose_i[2])
    d = w - pose_i[:2]
    return np.stack([ci * d[:, 0] + si * d[:, 1], -si * d[:, 0] + ci * d[:, 1]], 1)


class SessionNode:
    def __init__(
        self,
        session_id: int,
        poses: np.ndarray,
        xy_sets: list,
        budget: int = 64,
        device: str = "cpu",
        contrast_min: float = 3.0,
        agree_min: int = 4,
        seed: int = 0,
        k_cand: int = K_CAND,
    ):
        self.sid, self.poses, self.device = session_id, np.asarray(poses, float), device
        rng = np.random.default_rng(seed)
        self.xy = [
            x[rng.permutation(len(x))] for x in xy_sets
        ]  # shuffled once: a smaller budget takes a prefix
        self.M, self.contrast_min, self.agree_min, self.k_cand = (
            budget,
            contrast_min,
            agree_min,
            k_cand,
        )
        self.remote: dict = {}  # session -> {kf: (pose, ring, xy)}
        self.sent_bytes = 0
        self._own_win = None

    # ---- sending
    def window_own(self, i: int) -> np.ndarray:
        w = [
            carry(self.xy[j][: self.M], self.poses[j], self.poses[i])
            for o in OFFSETS
            if 0 <= (j := i + STEP * o) < len(self.xy)
        ]
        return np.concatenate(w) if w else np.zeros((0, 2))

    def broadcast(self, kf: int) -> bytes:
        ring = ring_descriptor(self.window_own(kf))
        msg = pack_broadcast(self.sid, kf, self.poses[kf], ring, self.xy[kf][: self.M])
        self.sent_bytes += len(msg)
        return msg

    # ---- receiving
    def ingest(self, msg: bytes) -> None:
        sid, kf, pose, ring, xy = unpack_broadcast(msg)
        self.remote.setdefault(sid, {})[kf] = (pose.astype(float), ring, xy.astype(float))

    def window_remote(self, sid: int, i: int) -> np.ndarray:
        R = self.remote[sid]
        w = [carry(R[j][2], R[j][0], R[i][0]) for o in OFFSETS if (j := i + STEP * o) in R]
        return np.concatenate(w) if w else np.zeros((0, 2))

    def _own_windows(self):
        if self._own_win is None:
            W = [self.window_own(i) for i in range(len(self.xy))]
            F = np.stack([ring_descriptor(w) for w in W])
            F = (F - F.mean(0)) / (F.std(0) + 1e-6)
            self._own_win = (W, F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9))
        return self._own_win

    def answer(self, sid: int, kf: int):
        """verify remote keyframe (sid, kf) against this session; -> (EDGE bytes or None, info dict)."""
        W, F = self._own_windows()
        wq = self.window_remote(sid, kf)
        rk = sorted(self.remote[sid])
        Fr = np.stack([self.remote[sid][j][1] for j in rk])
        Fr = (Fr - Fr.mean(0)) / (Fr.std(0) + 1e-6)
        fq = Fr[rk.index(kf)]
        fq = fq / max(np.linalg.norm(fq), 1e-9)
        cand = np.argsort(1.0 - F @ fq)[: self.k_cand]
        res = []
        for k in cand:
            s, T = verify_bev(wq, W[k], device=self.device)
            t3 = np.array([T[0, 2], T[1, 2], 0.0])
            c, sn = np.cos(self.poses[k][2]), np.sin(self.poses[k][2])
            res.append(
                (
                    s,
                    self.poses[k][:2] + np.array([c * t3[0] - sn * t3[1], sn * t3[0] + c * t3[1]]),
                    int(k),
                    T,
                )
            )
        sc = np.array([r[0] for r in res])
        res.sort(key=lambda r: -r[0])
        s, w, k, T = res[0]
        contrast = (s - np.median(sc)) / (1.4826 * np.median(np.abs(sc - np.median(sc))) + 1e-6)
        agree = int(sum(np.linalg.norm(r[1] - w) <= AGREE_M for r in res[:N_BEST]))
        info = {"score": float(s), "contrast": float(contrast), "agree": agree, "k": k}
        if contrast < self.contrast_min or agree < self.agree_min:
            return None, info
        T = refine_transform(wq, W[k], T)
        msg = pack_edge(self.sid, k, sid, kf, [T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])
        self.sent_bytes += len(msg)
        return msg, info


def fuse_sessions(poses: list, edges: list, spacing: int = 50):
    """consolidation: poses [n_s, 3] per session (own odometry frames); edges = EDGE messages (bytes) -> fused poses per session (common frame), kept-edge mask.
    The robust drift-field fusion (GNC-TLS + field prior) with the single inter-session sigma and the odometry sigma.
    """
    E = []
    for m in edges:
        o, ok, t, tk, z = unpack_edge(m)
        E.append((o, ok, t, tk, z.astype(float)))
    P = place_sessions([np.asarray(p, float) for p in poses], E)
    odo = [[(k, k + 1, relative(p[k], p[k + 1]), *ODO_SIGMA) for k in range(len(p) - 1)] for p in P]
    inter = [Edge(o, ok, t, tk, z, *INTER_SIGMA) for (o, ok, t, tk, z) in E]
    if not inter:
        return P, np.zeros(0, bool)
    F, keep = optimise_fields(P, odo, inter, spacing, return_weights=True)
    return F, keep
