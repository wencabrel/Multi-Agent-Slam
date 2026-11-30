"""Phase 6: does cross-session fusion of the verified place matches improve the trajectories?  (reference only for scoring and for the calibration pair)

1. Constraints between two sessions: per query keyframe the top-K candidates of the fused W7 ring distance are registered by verify_bev, the best is refined
   (refine_transform on the W7 centroid sets) and accepted if correlation >= 0.6 and >= 4 of the 5 best candidates imply the same query position (10 m) in
   the database odometry frame.  Opposite or same direction alike; nothing about heading is used.
2. Calibration pair (loop1 <-> loop2, NOT the evaluation pair): odometry sigma = RMS error of consecutive-keyframe relative poses against the reference;
   inter-session sigma = RMS error of the accepted constraints against the reference.  Both are then applied unchanged to the evaluation pair.
3. Evaluation pair (loop2 <-> loop3): SE(2) pose graph (core.consensus.trajectory_pgo), session 0's first pose fixed, session 1 initialised by the
   best-scoring constraint.  ATE of each session before / after (traj_eval.ate: rigid SE(3) Umeyama), z / roll / pitch kept from the odometry.
   Controls: no inter-session edges; the same number of edges with random wrong database keyframes.

usage: PYTHONPATH=. python experiments/phase6/multisession_pgo_eval.py --repo . --variant az30_rio_win150c100_ctrS --cache <w7cache dir> --evalpair loop2 loop3 --calpair loop1 loop2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.consensus.trajectory_pgo import align_session, inverse, optimise, relative, wrap
from core.descriptors.place_recognition import verify_bev
from core.fusion.cluster_matching import refine_transform

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("centroid_verify_eval", HERE.parent / "phase5/centroid_verify_eval.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
lde, R2, cpe = cv.lde, cv.R2, cv.cpe
spec2 = importlib.util.spec_from_file_location("run_front_end", HERE.parent / "run_front_end.py")
rfe = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(rfe)
te = rfe.traj_eval
K_CAND, SCORE_MIN, AGREE_MIN, N_BEST, AGREE_M = 30, 0.6, 4, 5, 10.0


def load_session(repo, name):
    s = f"ntu_{name}_oculii"
    z = np.load(repo / f"outputs/p5_snail/cache/{s}_ro.npz")
    kf = lde.proto_keyframes(z["p"])
    R, p, t = z["R"][kf], z["p"][kf], z["t"][kf]
    g = rfe.read_gt_odom(repo / f"data/ntu4dradlm/{name}/gt_odom.txt")
    gt4 = te.interp_gt(g.t, g.xyz, g.quat_xyzw, t)
    ref = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{s}/keyframes_gt.npz")
    return dict(s=s, R=R, p=p, t=t, pose=np.c_[p[:, 0], p[:, 1], np.arctan2(R[:, 1, 0], R[:, 0, 0])], gt4=gt4, ref_xy=ref["xy"], ref_yaw=ref["yaw"])


def make_ref_transform(E):
    psiE, Et = float(np.arctan2(E[1, 0], E[0, 0])), E[:2, 3]

    def ref_T(xa, ya, xb, yb):
        """(x, y, yaw) of radar frame a expressed in radar frame b, through the reference world frame."""
        def mp(X):
            body = (R2(psiE) @ X) + Et
            w = xa + R2(ya) @ body
            return R2(-psiE) @ (R2(-yb) @ (w - xb) - Et)
        o = mp(np.zeros(2))
        d = mp(np.array([1.0, 0.0])) - o
        return np.array([o[0], o[1], np.arctan2(d[1], d[0])])
    return ref_T


def constraints(repo, variant, cache, A, B, SA, SB, rng, allowed=None, tag=""):
    """accepted inter-session constraints from queries of A against B: [(q, k, (x, y, yaw), score)] (pose of A's keyframe q in B's keyframe k frame)."""
    def window(s):                                                    # read each array of the (large) npz ONCE
        z = np.load(cache / f"{s}.npz")
        return {"cent": z["cent"][:, :2], "off": z["off"]}
    WA, WB = window(SA["s"]), window(SB["s"])
    LB = {k: v for k, v in np.load(cache / f"light_{SB['s']}.npz").items()}
    D = np.load(repo / "outputs/p5_snail/variants" / variant / f"dist_{SA['s']}__{SB['s']}.npz")["FUSED_W7"]
    assert D.shape == (len(SA["pose"]), len(SB["pose"])) and len(WA["off"]) == len(SA["pose"]) + 1, "keyframe counts differ between the caches"
    if allowed is not None:                                           # e.g. pseudo-agents: only candidates the other chunk may supply
        D = np.where(allowed, D, np.inf)
    cf = cache / f"constraints_{SA['s']}__{SB['s']}{tag}.npz"
    if cf.exists():
        z = np.load(cf)
        return [(int(q), int(k), zz, float(s)) for q, k, zz, s in zip(z["q"], z["k"], z["z"], z["s"])]
    out = []
    for q in range(len(D)):
        wa = WA["cent"][WA["off"][q] : WA["off"][q + 1]]
        res = []
        for k in np.argsort(D[q])[:K_CAND]:
            wb = WB["cent"][WB["off"][k] : WB["off"][k + 1]]
            s, T = verify_bev(wa, wb)
            t3 = np.array([T[0, 2], T[1, 2], 0.0])
            res.append((s, LB["p"][k][:2] + (LB["R"][k] @ t3)[:2], int(k), T, wb))
        res.sort(key=lambda r: -r[0])
        s, w, k, T, wb = res[0]
        agree = sum(np.linalg.norm(r[1] - w) <= AGREE_M for r in res[:N_BEST])
        if s >= SCORE_MIN and agree >= AGREE_MIN:
            T = refine_transform(wa, wb, T)
            out.append((q, k, np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])]), float(s)))
    np.savez(cf, q=[o[0] for o in out], k=[o[1] for o in out], z=np.array([o[2] for o in out]).reshape(-1, 3), s=[o[3] for o in out])
    return out


def ate_of(S, poses):
    """ATE (m) of optimised SE(2) poses with z / roll / pitch from the odometry."""
    T = np.tile(np.eye(4), (len(poses), 1, 1))
    for i in range(len(poses)):
        dth = poses[i, 2] - S["pose"][i, 2]
        c, s = np.cos(dth), np.sin(dth)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        T[i, :3, :3] = Rz @ S["R"][i]
        T[i, :3, 3] = [poses[i, 0], poses[i, 1], S["p"][i, 2]]
    return te.ate(T, S["gt4"])[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--evalpair", nargs=2, required=True)
    ap.add_argument("--calpair", nargs=2, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    ref_T = make_ref_transform(cpe.pae.tcd.inv._livox_extrinsic(repo))
    rng = np.random.default_rng(0)
    S = {n: load_session(repo, n) for n in set(a.evalpair) | set(a.calpair)}
    # ---- calibration on the calibration pair
    c1, c2 = a.calpair
    cal = constraints(repo, a.variant, a.cache, c1, c2, S[c1], S[c2], rng)
    e_t, e_r = [], []
    for q, k, z, s in cal:
        g = ref_T(S[c1]["ref_xy"][q], S[c1]["ref_yaw"][q], S[c2]["ref_xy"][k], S[c2]["ref_yaw"][k])
        e_t.append(np.linalg.norm(z[:2] - g[:2]))
        e_r.append(wrap(z[2] - g[2]))
    rob_t = lambda e: float(np.median(e) / 1.1774)                 # 2-D error norm: Rayleigh median = 1.1774 sigma
    rob_r = lambda e: float(1.4826 * np.median(np.abs(e)))
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
    sig_t_x, sig_r_x = rob_t(e_t), rob_r(e_r)
    rms_x = (rms(e_t), rms(e_r))
    o_t, o_r = [], []
    for n in (c1,):                                                   # odometry sigma from the calibration session loop1 only (not an evaluation session)
        for k in range(len(S[n]["pose"]) - 1):
            g = ref_T(S[n]["ref_xy"][k + 1], S[n]["ref_yaw"][k + 1], S[n]["ref_xy"][k], S[n]["ref_yaw"][k])
            o = relative(S[n]["pose"][k], S[n]["pose"][k + 1])
            o_t.append(np.linalg.norm(o[:2] - g[:2]))
            o_r.append(wrap(o[2] - g[2]))
    sig_t_o, sig_r_o = rob_t(o_t), rob_r(o_r)
    rms_o = (rms(o_t), rms(o_r))
    print(json.dumps({"calibration_pair": f"{c1}->{c2}", "accepted_constraints": len(cal), "robust_sigma": {"inter_t_m": round(sig_t_x, 2), "inter_r_deg": round(np.degrees(sig_r_x), 2), "odo_t_m_per_10m": round(sig_t_o, 3), "odo_r_deg_per_10m": round(np.degrees(sig_r_o), 3)},
                      "rms_for_reference": {"inter_t_m": round(rms_x[0], 2), "inter_r_deg": round(np.degrees(rms_x[1]), 2), "odo_t_m": round(rms_o[0], 3), "odo_r_deg": round(np.degrees(rms_o[1]), 3)}}), flush=True)
    # ---- evaluation pair.  Edge (i, j, z): pose of node j in the frame of node i.  Nodes 0..na-1 = session e1, na.. = session e2.
    e1, e2 = a.evalpair
    SA, SB = S[e1], S[e2]
    ab = constraints(repo, a.variant, a.cache, e1, e2, SA, SB, rng)                  # (q in A, k in B): pose of A's q in B's k frame
    ba = constraints(repo, a.variant, a.cache, e2, e1, SB, SA, rng)                  # (q in B, k in A): pose of B's q in A's k frame
    na = len(SA["pose"])
    poses0 = np.vstack([SA["pose"], SB["pose"]])
    odo = [(k, k + 1, relative(SA["pose"][k], SA["pose"][k + 1]), sig_t_o, sig_r_o) for k in range(na - 1)]
    odo += [(na + k, na + k + 1, relative(SB["pose"][k], SB["pose"][k + 1]), sig_t_o, sig_r_o) for k in range(len(SB["pose"]) - 1)]
    inter = [(na + k, q, z, sig_t_x, sig_r_x, s) for q, k, z, s in ab] + [(k, na + q, z, sig_t_x, sig_r_x, s) for q, k, z, s in ba]
    if not inter:
        print(json.dumps({"evalpair": f"{e1}<->{e2}", "accepted_constraints": 0}))
        return
    # session e2 starts inside the basin: from the best-scoring constraint, rows na.. are moved so that this edge is satisfied
    i, j, z, _st, _sr, _s = max(inter, key=lambda e: e[5])
    if j >= na:                                                       # (A node i, B node j, z)
        P0 = align_session(poses0, slice(na, None), i, j, z)
    else:                                                             # (B node i, A node j, z): B's pose in A's frame is the inverse of z
        P0 = align_session(poses0, slice(na, None), j, i, inverse(z))
    inter_e = [e[:5] for e in inter]
    res = {}
    for label, edges in (("odometry_only", odo), ("fused", odo + inter_e)):
        P = optimise(P0, edges)
        res[label] = {e1: round(float(ate_of(SA, P[:na])), 2), e2: round(float(ate_of(SB, P[na:])), 2)}
    wrong = []
    for (i, j, z, st, sr, _s) in inter:                               # same edges, the database keyframe replaced by a random one of its session
        if j >= na:
            wrong.append((i, na + int(rng.integers(0, len(SB["pose"]))), z, st, sr))
        else:
            wrong.append((int(rng.integers(0, na)), j, z, st, sr))
    P = optimise(P0, odo + wrong)
    res["random_wrong_edges"] = {e1: round(float(ate_of(SA, P[:na])), 2), e2: round(float(ate_of(SB, P[na:])), 2)}
    print(json.dumps({"evalpair": f"{e1}<->{e2}", "accepted_constraints": {"A_to_B": len(ab), "B_to_A": len(ba)},
                      "ate_m_odometry_before": {e1: round(float(ate_of(SA, SA["pose"])), 2), e2: round(float(ate_of(SB, SB["pose"])), 2)}, "ate_m": res}), flush=True)

if __name__ == "__main__":
    main()
