"""Splitting a session at data gaps into continuous segments (Phase 6).  NOT used by default: measured to HURT (see experiments/phase6/gap_eval.py).

Design: docs/design/riemannian_admm.md

The drift field is smooth, and the odometry across a data gap (loop2: 36 s, loop1: 19 s of missing radar frames) is a jump of tens of metres, not drift.  Each continuous stretch is
therefore treated as its own session in the graph: its own pose chain and field, tied to the others only by the inter-session edges.  `split` re-indexes sessions, odometry and
edges; `merge` puts the segments of the solution back into per-session arrays.
"""

from __future__ import annotations

import numpy as np

from core.consensus.trajectory_pgo import relative


def gap_segments(t: np.ndarray, thresh: float = 8.0):
    """[(a, b)) index ranges of the continuous stretches of a keyframe time series: a gap = consecutive keyframes more than `thresh` seconds apart."""
    cut = np.flatnonzero(np.diff(t) > thresh) + 1
    b = [0, *cut.tolist(), len(t)]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]


LINK_M_PER_S, LINK_DEG_PER_S = 2.0, 0.5


def split(P, edges, t_list, odo_sigma, thresh=8.0, cuts=None, soft_links=True):
    """P: per-session poses; edges: tuples (owner, node, other, node2, z, st, sr, score); t_list: per-session keyframe times.
    The odometry across a gap is kept as a SOFT inter-segment edge (relative pose from the odometry, sigma growing with the gap: LINK_M_PER_S m and LINK_DEG_PER_S deg per second of
    missing data): a jump is allowed, but a segment without any inter-session edge is not left unconstrained (cutting the link entirely put loop2 at 534 m).
    cuts: optional per-session lists of keyframe indices at which to cut INSTEAD of the time gaps (pseudo-multi-agent: every chunk is an independent agent); soft_links=False removes
    the odometry link across a cut altogether.
    -> (P_seg, odo_seg, edges_seg, seg_map) with seg_map[i] = (session, a, b)."""
    seg_map, lookup = [], []
    for s, t in enumerate(t_list):
        look = np.zeros((len(t), 2), int)
        bounds = [0, *sorted(int(c) for c in cuts[s]), len(t)] if cuts is not None else None
        for a, b in (
            [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
            if bounds
            else gap_segments(t, thresh)
        ):
            look[a:b, 0] = len(seg_map)
            look[a:b, 1] = np.arange(b - a)
            seg_map.append((s, a, b))
        lookup.append(look)
    P_seg = [P[s][a:b].copy() for s, a, b in seg_map]
    odo = [
        [(k, k + 1, relative(p[k], p[k + 1]), *odo_sigma) for k in range(len(p) - 1)] for p in P_seg
    ]
    out = []
    for e in edges:
        (so, no), (st, nt) = lookup[e[0]][e[1]], lookup[e[2]][e[3]]
        out.append((int(so), int(no), int(st), int(nt), *e[4:]))
    for si, (s, a, b) in enumerate(seg_map):
        if (
            a > 0 and soft_links
        ):  # soft link to the previous segment of the same session: pose of this segment's first keyframe in the previous one's last
            gap = float(t_list[s][a] - t_list[s][a - 1])
            out.append(
                (
                    si - 1,
                    a - 1 - seg_map[si - 1][1],
                    si,
                    0,
                    relative(P[s][a - 1], P[s][a]),
                    LINK_M_PER_S * gap,
                    np.radians(LINK_DEG_PER_S * gap),
                    0.0,
                )
            )
    return P_seg, odo, out, seg_map


def merge(P_seg, seg_map, sizes):
    """segments -> per-session arrays (same row layout as the input sessions)."""
    out = [np.zeros((n, P_seg[0].shape[1])) for n in sizes]
    for p, (s, a, b) in zip(P_seg, seg_map):
        out[s][a:b] = p
    return out
