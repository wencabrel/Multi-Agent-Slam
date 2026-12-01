"""Initial placement of the sessions in the anchor session's frame by consensus among the inter-session edges (Phase 6).

Design: docs/design/riemannian_admm.md

Every edge between a not-yet-placed session and a placed one proposes a rigid offset (so that the edge is satisfied); the offset that most other edges agree with
(within `tol_m` and `tol_deg`, loose because the odometry drifts over hundreds of metres) is applied.  A single best-scoring edge fails when it is wrong (loop1 ATE 1091 m).
"""

from __future__ import annotations

import numpy as np

from core.consensus.trajectory_pgo import compose, inverse


MIN_SUPPORT = 8      # edges that must agree with the chosen offset; the real datasets have >= 30.  Below it the sessions are NOT placed: three inconsistent edges placed library/library_night 157 m apart


def place_sessions(P, inter, anchor=0, tol_m=30.0, tol_deg=15.0, min_support=1, return_support=False):
    """P: list of [n_s, 3] poses (each in its own odometry frame); inter: [(owner, node_o, other, node_t, z, ...)] with z = pose of (other, node_t) in the frame of
    (owner, node_o).  -> list of poses, all in the anchor's frame (sessions without any edge to the placed ones are left as they are)."""
    P = [p.copy() for p in P]
    placed = {anchor}
    support = {}
    progress = True
    while progress:
        progress = False
        for s in range(len(P)):
            if s in placed:
                continue
            cur, tgt = [], []
            for e in inter:
                if e[0] == s and e[2] in placed:                       # s owns the edge: its node e[1] relates to the placed node e[3] by z
                    cur.append(P[s][e[1]])
                    tgt.append(compose(P[e[2]][e[3]], inverse(e[4])))
                elif e[2] == s and e[0] in placed:                     # a placed session owns it: s's node e[3] sits at compose(placed node, z)
                    cur.append(P[s][e[3]])
                    tgt.append(compose(P[e[0]][e[1]], e[4]))
            if not cur:
                continue
            cur, tgt = np.array(cur), np.array(tgt)
            dth = (tgt[:, 2] - cur[:, 2] + np.pi) % (2 * np.pi) - np.pi
            c, sn = np.cos(dth), np.sin(dth)
            t = tgt[:, :2] - np.stack([c * cur[:, 0] - sn * cur[:, 1], sn * cur[:, 0] + c * cur[:, 1]], 1)
            best, best_n = 0, -1
            for i in range(len(cur)):
                mx = c[i] * cur[:, 0] - sn[i] * cur[:, 1] + t[i, 0]
                my = sn[i] * cur[:, 0] + c[i] * cur[:, 1] + t[i, 1]
                ok = (np.hypot(mx - tgt[:, 0], my - tgt[:, 1]) < tol_m) & (np.abs((cur[:, 2] + dth[i] - tgt[:, 2] + np.pi) % (2 * np.pi) - np.pi) < np.radians(tol_deg))
                if ok.sum() > best_n:
                    best, best_n = i, int(ok.sum())
            support[s] = best_n
            if best_n < min_support:                                   # not enough agreeing edges: leave the session where it is (unplaced)
                continue
            R_ = np.array([[c[best], -sn[best]], [sn[best], c[best]]])
            P[s][:, :2] = P[s][:, :2] @ R_.T + t[best]
            P[s][:, 2] = (P[s][:, 2] + dth[best] + np.pi) % (2 * np.pi) - np.pi
            placed.add(s)
            progress = True
    return (P, support) if return_support else P
