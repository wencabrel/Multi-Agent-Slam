"""Phase 6: bytes actually exchanged per session (guideline: median <= 10 KB/s per session), from really packed messages (core.comm.payload).

Per dataset (NTU: 3 sessions from the equal-bytes experiment's point sets and verified edges; SNAIL: 3 sessions) and budget M:
 ONLINE      every keyframe a session broadcasts odometry pose + ring descriptor + M positions (pack_broadcast); a verified edge costs one EDGE message (pack_edge) sent by the answering
             session; bytes per second per session in windows of WINDOW_S seconds of its own time: median / p95 / max.  (broadcast counted once; x(S-1) if unicast.)
 CONSOLIDATION  edge audit = every session sends its keyframe odometry poses once (pack_poses); then ITERS ADMM iterations in which each session sends the separator poses of
             its edges (as owner: y_e, as the other end: x_q); total MB, and the average bytes per second if it were spread over the session.
No reference is read.

usage: PYTHONPATH=. python experiments/phase6/payload_bytes_eval.py --repo . --ntu-pts <ptsets> --ntu-edges <payload dir> --snail <snail dir> --iters 185
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.comm.payload import ByteMeter, pack_broadcast, pack_edge, pack_poses

HERE = Path(__file__).resolve().parent


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


pc = _load(HERE / "payload_compare.py", "payload_compare")
se = _load(HERE / "snail_eval.py", "snail_eval")
WINDOW_S = 10.0


def account(name, sess, edges, iters, M):
    """sess: {id: dict(t, pts, cnt, R, p)}; edges: [(owner_id, owner_kf, other_id, other_kf, z, t_query)] -> report."""
    meter = ByteMeter()
    ring = {}
    for i, Z in sess.items():
        ring[i] = [se.ring(w) for w in pc.windows_points(Z, 512)]
        for k in range(len(Z["t"])):
            xy = Z["pts"][k, : min(M, Z["cnt"][k]), :2]
            meter.add("broadcast", i, Z["t"][k], len(pack_broadcast(i, k, Z["pose"][k], ring[i][k], xy)))
    for (o, ok_, t_, tk, z, tq) in edges:
        meter.add("edge", o, tq, len(pack_edge(o, ok_, t_, tk, z)))
    out = {"dataset": name, "M": M, "sessions": {}}
    for i, Z in sess.items():
        t0, t1 = Z["t"][0], Z["t"][-1]
        online = meter.per_window(i, t0, t1, WINDOW_S, kinds=("broadcast", "edge"))
        audit = len(pack_poses(i, 0, Z["pose"]))
        own = sum(1 for e in edges if e[0] == i)
        oth = sum(1 for e in edges if e[2] == i)
        per_iter = len(pack_poses(i, 0, np.zeros((own + oth, 3))))
        consol = audit + iters * per_iter
        dur = t1 - t0
        out["sessions"][str(i)] = {"keyframes": int(len(Z["t"])), "duration_s": round(float(dur), 0), "bytes_per_keyframe_broadcast": int(round(meter.total("broadcast", i) / len(Z["t"]))),
                                   "online_KB_per_s": {"median": round(float(np.median(online)) / 1e3, 3), "p95": round(float(np.percentile(online, 95)) / 1e3, 3), "max": round(float(online.max()) / 1e3, 3)},
                                   "edge_messages": own, "audit_KB": round(audit / 1e3, 1), "consolidation_MB": round(consol / 1e6, 3), "consolidation_avg_KB_per_s_if_spread": round(consol / dur / 1e3, 3),
                                   "total_avg_KB_per_s": round((meter.total(None, i) + consol) / dur / 1e3, 3)}
    return out


def ntu(a, M):
    spec = importlib.util.spec_from_file_location("admm_eval", HERE / "admm_eval.py")
    ae = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ae)
    names = ae.NAMES
    S = {n: ae.m.load_session(a.repo, n) for n in names}
    sess = {}
    for i, n in enumerate(names):
        Z = dict(np.load(a.ntu_pts / f"pts_ntu_{n}_oculii.npz"))
        Z["t"], Z["pose"] = S[n]["t"], S[n]["pose"]
        sess[i] = Z
    edges = []
    for ia, A in enumerate(names):
        for ib, B in enumerate(names):
            if A == B:
                continue
            z = np.load(a.ntu_edges / f"constraints_points_{M}_{A}__{B}.npz")
            ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
            edges += [(ib, int(k), ia, int(q), zz, S[A]["t"][int(q)]) for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok])]
    return account("NTU4DRadLM loop1/2/3", sess, edges, a.iters, M)


def snail(a, M):
    sess = {}
    for i, n in enumerate(se.NAMES):
        Z = se.load(a.snail, n)
        sess[i] = Z
    edges = []
    for ia, A in enumerate(se.NAMES):
        for ib, B in enumerate(se.NAMES):
            if A == B:
                continue
            z = np.load(a.snail / f"constraints_{M}_{A}__{B}.npz")
            ok = (z["contrast"] >= 3) & (z["agree"] >= 4)
            edges += [(ib, int(k), ia, int(q), zz, sess[ia]["t"][int(q)]) for q, k, zz in zip(z["q"][ok], z["k"][ok], z["z"][ok])]
    return account("SNAIL R/S/D", sess, edges, a.iters, M)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ntu-pts", type=Path, required=True)
    ap.add_argument("--ntu-edges", type=Path, required=True)
    ap.add_argument("--snail", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=185)
    ap.add_argument("--M", type=int, nargs="+", default=[64, 128])
    a = ap.parse_args()
    a.repo = a.repo.resolve()
    for M in a.M:
        for f in (ntu, snail):
            print(json.dumps(f(a, M)), flush=True)


if __name__ == "__main__":
    main()
