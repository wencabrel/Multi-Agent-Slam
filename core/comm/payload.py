"""Wire format and byte accounting of the multi-session exchange (Phase 6).

Design: docs/design/cluster_fusion.md

Messages (little endian; every message starts with an 8-byte header: type u8, session u8, keyframe / sequence id u32, count u16):
  BROADCAST  one per keyframe: odometry pose (x, y, yaw float32 = 12 B; the receiver needs it to assemble the sender's multi-keyframe window) + ring descriptor (RING_DIM float16)
             + `count` centroid / point positions (x, y float16 = 4 B each, keyframe frame)
  EDGE       one per accepted inter-session constraint, 23 B: type u8, owner session u8, owner keyframe u32, other session u8, other keyframe u32, relative pose (x, y, yaw float32)
  POSES      the keyframe odometry poses of a session (the edge audit) or the separator poses of a consensus iteration: `count` x (x, y, yaw float32 = 12 B)
Nothing else is exchanged.  `measure` / `ByteMeter` count the bytes of the actually packed messages.
"""

from __future__ import annotations

import struct
from collections import defaultdict

import numpy as np

HDR = struct.Struct("<BBIH")  # 8 bytes
EDGE = struct.Struct(
    "<BBIBI3f"
)  # 23 bytes: type, owner session, owner keyframe, other session, other keyframe, relative pose
T_BROADCAST, T_EDGE, T_POSES = 1, 2, 3
RING_DIM = 10


def pack_broadcast(session: int, kf: int, pose, ring: np.ndarray, xy: np.ndarray) -> bytes:
    xy = np.asarray(xy, np.float16).reshape(-1, 2)
    r = np.zeros(RING_DIM, np.float16)
    r[: min(RING_DIM, len(ring))] = np.asarray(ring, np.float16)[:RING_DIM]
    return (
        HDR.pack(T_BROADCAST, session, kf, len(xy))
        + np.asarray(pose, np.float32).tobytes()
        + r.tobytes()
        + xy.tobytes()
    )


def unpack_broadcast(b: bytes):
    t, session, kf, n = HDR.unpack_from(b, 0)
    assert t == T_BROADCAST
    o = HDR.size
    pose = np.frombuffer(b, np.float32, 3, o).copy()
    ring = np.frombuffer(b, np.float16, RING_DIM, o + 12).astype(np.float32)
    xy = np.frombuffer(b, np.float16, 2 * n, o + 12 + 2 * RING_DIM).astype(np.float32).reshape(n, 2)
    return session, kf, pose, ring, xy


def pack_edge(owner: int, owner_kf: int, other: int, other_kf: int, z) -> bytes:
    return EDGE.pack(T_EDGE, owner, owner_kf, other, other_kf, *map(float, z))


def unpack_edge(b: bytes):
    t, owner, owner_kf, other, other_kf, x, y, yaw = EDGE.unpack(b)
    assert t == T_EDGE
    return owner, owner_kf, other, other_kf, np.array([x, y, yaw], np.float32)


def pack_poses(session: int, seq: int, poses: np.ndarray) -> bytes:
    p = np.asarray(poses, np.float32).reshape(-1, 3)
    return HDR.pack(T_POSES, session, seq, len(p)) + p.tobytes()


def unpack_poses(b: bytes):
    t, session, seq, n = HDR.unpack_from(b, 0)
    assert t == T_POSES
    return session, seq, np.frombuffer(b, np.float32, 3 * n, HDR.size).reshape(n, 3)


class ByteMeter:
    """bytes per message kind and session, with the time they were sent."""

    def __init__(self):
        self.rows = []

    def add(self, kind: str, session: int, t: float, nbytes: int):
        self.rows.append((kind, session, float(t), int(nbytes)))

    def total(self, kind=None, session=None) -> int:
        return sum(
            r[3]
            for r in self.rows
            if (kind is None or r[0] == kind) and (session is None or r[1] == session)
        )

    def per_window(
        self, session: int, t0: float, t1: float, window_s: float = 10.0, kinds=None
    ) -> np.ndarray:
        """bytes per second of `session` in consecutive windows of window_s over [t0, t1]."""
        n = max(1, int(np.ceil((t1 - t0) / window_s)))
        out = np.zeros(n)
        for k, s, t, b in self.rows:
            if s == session and (kinds is None or k in kinds):
                out[min(n - 1, max(0, int((t - t0) / window_s)))] += b
        return out / window_s

    def by_kind(self):
        d = defaultdict(int)
        for k, _s, _t, b in self.rows:
            d[k] += b
        return dict(d)
