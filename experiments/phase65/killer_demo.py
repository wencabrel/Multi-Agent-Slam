"""Phase 6.5: day <-> night killer demo, scored against a LiDAR reference (the reference is a SCORING input only; the method = Phase 6 pipeline on radar + IMU).

Method (unchanged Phase 6): planar radar-inertial odometry caches (experiments/phase6/superdr_odometry.py), keyframe windows, ring retrieval + geometry-only verification, rigid placement, drift-field fusion
(experiments/phase6/superdr_pair_eval.py).  Scoring (this file):
  * reference: LiDAR odometry of each session (experiments/phase65/reference_lidar_odometry.py); the night reference is moved into the day reference's world piecewise (register_night_to_day.py);
  * trajectory: ATE of the odometry (each session aligned to its own reference: the best case), of the rigid placement and of the fused poses (ONE rigid alignment for the pair, fitted on both sessions);
  * map (bird's-eye view, the odometry is planar): radar static points of every frame with sensor-relative height in BAND, voxel VOX, placed with each pose source; F-score at TAU against the union LiDAR reference
    (structure points in the same height band, voxel VOX).  precision = share of radar voxels within TAU of a reference voxel; recall = share of the reference voxels that lie within COVER_M of the ORACLE radar map (the
    radar placed with the reference poses: what the radar can see) and within TAU of the radar map.  Reported on the UNION of the two sessions' coverage and on the OVERLAP only (reference voxels the oracle map of
    BOTH sessions covers: no coverage gain possible there).

usage: PYTHONPATH=. python experiments/phase65/killer_demo.py --repo . --cache <superdr cache dir> --day canteen --night canteen_night --out outputs/phase65
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from core.consensus.central_field import optimise_fields
from core.consensus.placement import MIN_SUPPORT, place_sessions
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import compose, inverse, relative

HERE = Path(__file__).resolve().parent
BAND, VOX, TAUS, COVER_M, MIN_FIT = (-0.4, 3.0), 0.5, (1.0, 2.0), 12.0, 0.9
R_CAN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])           # canonical <- car


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


sp = _load(HERE.parent / "phase6/superdr_pair_eval.py", "superdr_pair_eval")
pc, se = sp.pc, sp.se


def consistent_edges(P, inter, tol_m: float = 30.0, tol_deg: float = 15.0):
    """the edges that agree with the placement P (same tolerances as place_sessions): edge (owner, node_o, other, node_t, z) holds if compose(P[owner][node_o], z) lands on P[other][node_t]"""
    keep = []
    for e in inter:
        pred = compose(P[e[0]][e[1]], e[4])
        tgt = P[e[2]][e[3]]
        if np.hypot(*(pred[:2] - tgt[:2])) < tol_m and abs(np.angle(np.exp(1j * (pred[2] - tgt[2])))) < np.radians(tol_deg):
            keep.append(e)
    return keep


def candidates_topm(WA, WB, D, LB, k_cand: int, m: int):
    """the m best VERIFIED candidates of every query (not only the best one): -> [(q, k, z = (x, y, theta) of the refined transform, score)].  Verification is the BEV correlation of the pipeline over the k_cand shortlist."""
    out = []
    for q in range(len(D)):
        wa = WA[q]
        res = []
        for k in np.argsort(D[q])[:k_cand]:
            s, T = pc.verify_bev(wa, WB[k])
            res.append((float(s), int(k), T))
        res.sort(key=lambda r: -r[0])
        for s, k, T in res[:m]:
            T2 = pc.refine_transform(wa, WB[k], T)
            out.append((q, k, np.array([T2[0, 2], T2[1, 2], np.arctan2(T2[1, 0], T2[0, 0])]), s))
    return out


def place_by_votes(P0, hyps, tol_m: float = 10.0, tol_deg: float = 8.0):
    """place session 1 in session 0's frame from MANY candidate matches per query: every hypothesis (owner, node_o, other, node_t, z, score) proposes a rigid offset; the offset that the most DISTINCT QUERIES
    agree with (the same tolerances as place_sessions) wins (ties: the larger sum of the best scores).  -> (placed poses, number of supporting queries, the supporting edges: the best-scoring agreeing candidate of each supporting query)"""
    cur, tgt, qid, sc, ed, qmap = [], [], [], [], [], {}
    for e in hyps:
        if e[0] == 1 and e[2] == 0:
            cur.append(P0[1][e[1]]); tgt.append(compose(P0[0][e[3]], inverse(e[4])))
        elif e[2] == 1 and e[0] == 0:
            cur.append(P0[1][e[3]]); tgt.append(compose(P0[0][e[1]], e[4]))
        else:
            continue
        qid.append(qmap.setdefault((e[2], e[3]), len(qmap))); sc.append(e[5]); ed.append(e[:5])
    if not cur:
        return [p.copy() for p in P0], 0, []
    cur, tgt, qid, sc = np.array(cur), np.array(tgt), np.array(qid), np.array(sc)
    dth = (tgt[:, 2] - cur[:, 2] + np.pi) % (2 * np.pi) - np.pi
    c, sn = np.cos(dth), np.sin(dth)
    t = tgt[:, :2] - np.stack([c * cur[:, 0] - sn * cur[:, 1], sn * cur[:, 0] + c * cur[:, 1]], 1)
    best, best_key, best_ok = 0, (-1, -1.0), None
    for i in range(len(cur)):
        mx = c[i] * cur[:, 0] - sn[i] * cur[:, 1] + t[i, 0]
        my = sn[i] * cur[:, 0] + c[i] * cur[:, 1] + t[i, 1]
        ok = (np.hypot(mx - tgt[:, 0], my - tgt[:, 1]) < tol_m) & (np.abs((cur[:, 2] + dth[i] - tgt[:, 2] + np.pi) % (2 * np.pi) - np.pi) < np.radians(tol_deg))
        nq = len(np.unique(qid[ok]))
        top = np.array([sc[ok & (qid == u)].max() for u in np.unique(qid[ok])]).sum()
        if (nq, top) > best_key:
            best, best_key, best_ok = i, (nq, top), ok
    pick = []
    for u in np.unique(qid[best_ok]):
        idx = np.nonzero(best_ok & (qid == u))[0]
        pick.append(idx[np.argmax(sc[idx])])
    pick = np.array(pick)
    dth_f = float(np.angle(np.exp(1j * dth[pick]).mean()))                      # least-squares refit over the supporting candidates (one per query)
    cf, sf = np.cos(dth_f), np.sin(dth_f)
    t_f = (tgt[pick, :2] - np.stack([cf * cur[pick, 0] - sf * cur[pick, 1], sf * cur[pick, 0] + cf * cur[pick, 1]], 1)).mean(0)
    P = [p.copy() for p in P0]
    R_ = np.array([[cf, -sf], [sf, cf]])
    P[1][:, :2] = P[1][:, :2] @ R_.T + t_f
    P[1][:, 2] = (P[1][:, 2] + dth_f + np.pi) % (2 * np.pi) - np.pi
    return P, int(best_key[0]), [ed[i] for i in pick]


def fuse_pair(cache: Path, a: str, b: str, M: int = 128, accept: str = "phase6", min_support: int = MIN_SUPPORT, top_m: int = 5, local_field: bool = True, vote_tol=(10.0, 8.0)):
    """The Phase 6 steps of superdr_pair_eval.main, returning the poses: -> (SA, SB, Pb (placement), Pf (fused) or None, info).
    accept = "phase6": a query is accepted when contrast >= 3 AND >= 4 of its 5 best candidates agree (the Phase 6 rule);
    accept = "consensus": contrast >= 3 only (the agreement test needs a long overlap and rejects confident matches at the edge of a narrow one: measured 2026-12-04 on the pseudo-agent splits, 35 of 62
    correct matches kept, 10 wrong kept); the placement consensus (>= MIN_SUPPORT edges agreeing on one offset) decides, and only the edges consistent with it go to the drift-field fusion;
    accept = "multihyp": the top `top_m` VERIFIED candidates of every query vote for the session offset and the offset with the most distinct supporting queries wins (see place_by_votes).  Measured on library day / night
    (the night run goes the opposite way): a correct pose is in the shortlist of 18 of 18 night queries but the best-scoring candidate is correct for 8, and correct and wrong winners have the same score (0.44 / 0.43)."""
    SA, SB = sp.session(cache, a), sp.session(cache, b)
    sess = [SA, SB]
    inter, hyps = [], []
    for ia in range(2):
        for ib in range(2):
            if ia == ib:
                continue
            ZA, ZB = sess[ia], sess[ib]
            fa = np.stack([se.ring(w) for w in pc.windows_points(ZA, 512)])
            fb = np.stack([se.ring(w) for w in pc.windows_points(ZB, 512)])
            z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)
            fa, fb = z(fa), z(fb)
            fa /= np.maximum(np.linalg.norm(fa, axis=1, keepdims=True), 1e-9)
            fb /= np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-9)
            D = 1.0 - fa @ fb.T
            pc.K_CAND = min(30, D.shape[1])
            if accept == "multihyp":
                cands = candidates_topm(pc.windows_points(ZA, M), pc.windows_points(ZB, M), D, {"p": ZB["p"], "R": ZB["R"]}, min(60, D.shape[1]), top_m)
                hyps += [(ib, int(k), ia, int(q), zz, s_) for q, k, zz, s_ in cands]
                continue
            cons = pc.constraints(pc.windows_points(ZA, M), pc.windows_points(ZB, M), D, {"p": ZB["p"], "R": ZB["R"]})
            inter += [(ib, int(k), ia, int(q), zz) for q, k, zz, s, c, ag in cons if c >= 3 and (accept == "consensus" or ag >= min(4, pc.K_CAND))]
    info = {"accepted_edges": len(inter) if accept != "multihyp" else len(hyps), "accept_rule": accept}
    P0 = [SA["pose"].copy(), SB["pose"].copy()]
    odo = [[(k, k + 1, relative(p[k], p[k + 1]), *sp.ODO) for k in range(len(p) - 1)] for p in P0]
    if accept == "multihyp":
        Pb, n_sup, inter = place_by_votes(P0, hyps, *vote_tol)
        info["placement_support_edges"] = {"1": n_sup}
        info["edges_consistent_with_placement"] = len(inter)
        info["edge_list"] = [[int(e[0]), int(e[1]), int(e[2]), int(e[3])] for e in inter]          # (owner session, owner keyframe, other session, other keyframe): the messages the bandwidth accounting packs
        if n_sup < min_support:
            info["verdict"] = f"insufficient evidence: placement supported by {n_sup} queries (< {min_support}); not fused"
            return SA, SB, None, None, info
        Pf = optimise_fields(Pb, odo, [Edge(e[0], e[1], e[2], e[3], e[4], *sp.INTER) for e in inter], sp.KNOT, local_field=local_field)
        return SA, SB, Pb, Pf, info
    if len(inter) < 3:
        info["verdict"] = "fewer than 3 accepted edges: not fused"
        return SA, SB, None, None, info
    Pb, support = place_sessions(P0, inter, min_support=min_support, return_support=True)
    info["placement_support_edges"] = {str(k): int(v) for k, v in support.items()}
    if any(v < min_support for v in support.values()) or 1 not in support:
        info["verdict"] = f"insufficient evidence: placement supported by {support.get(1, 0)} edges (< {min_support}); not fused"
        return SA, SB, None, None, info
    if accept == "consensus":
        inter = consistent_edges(Pb, inter)
        info["edges_consistent_with_placement"] = len(inter)
    Pf = optimise_fields(Pb, odo, [Edge(e[0], e[1], e[2], e[3], e[4], *sp.INTER) for e in inter], sp.KNOT, local_field=local_field)
    return SA, SB, Pb, Pf, info


def frame_transforms(S, Pk):
    """per radar frame: SE(2) world transform G (x, y, theta) taking the odometry frame to the pose source Pk (placement or fused), as in superdr_pair_eval.world()."""
    fr = S["frames"]
    G = np.array([compose(Pk[k], inverse(S["pose"][k])) for k in range(len(Pk))])
    G[:, 2] = np.unwrap(G[:, 2])
    return np.stack([np.interp(fr["t"], S["t"], G[:, c]) for c in range(3)], 1)


def place_xy(x: np.ndarray, G: np.ndarray) -> np.ndarray:
    c, s = np.cos(G[2]), np.sin(G[2])
    return np.stack([c * x[:, 0] - s * x[:, 1] + G[0], s * x[:, 0] + c * x[:, 1] + G[1]], 1)


def radar_world(S, G, per_frame: int = 150, seed: int = 0):
    """static radar points (band-filtered) and frame positions in the frame defined by the per-frame transforms G"""
    fr = S["frames"]
    rng = np.random.default_rng(seed)
    pts, pos = [], []
    for f in range(len(fr["R"])):
        Q = fr["pts"][fr["off"][f] : fr["off"][f + 1], :3]
        Q = Q[(Q[:, 2] >= BAND[0]) & (Q[:, 2] <= BAND[1])]
        if len(Q) > per_frame:
            Q = Q[rng.choice(len(Q), per_frame, replace=False)]
        w = (Q @ fr["R"][f].T + fr["p"][f])[:, :2]
        pts.append(place_xy(w, G[f]))
        pos.append(place_xy(fr["p"][f][None, :2], G[f])[0])
    return np.concatenate(pts), np.array(pos)


def umeyama2d(src: np.ndarray, dst: np.ndarray):
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - md).T @ (src - ms))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, d]) @ Vt
    return R, md - R @ ms


def apply(R, t, X):
    return X @ R.T + t


def voxels(X: np.ndarray) -> np.ndarray:
    return np.unique(np.floor(X / VOX).astype(np.int64), axis=0) * VOX + VOX / 2


# ---------- references ----------
def ref_pose_at(repo: Path, seq: str, t_query: np.ndarray, to_day: np.ndarray | None = None):
    """reference (x, y, theta) of the canonical radar frame at t_query; to_day: per-scan 4x4 (night world -> day world) or None"""
    r = np.load(repo / f"outputs/phase65/ref_{seq}.npz")
    T = r["T"].copy()
    if to_day is not None:
        T = np.einsum("nij,njk->nik", to_day, T)
    R = T[:, :3, :3] @ R_CAN.T
    t = r["t"]
    tq = np.clip(t_query, t[0], t[-1])
    xy = np.stack([np.interp(tq, t, T[:, k, 3]) for k in range(2)], 1)
    th = np.arctan2(*Slerp(t, Rot.from_matrix(R))(tq).as_matrix()[:, [1, 0], 0].T)
    return np.c_[xy, th]


def lidar_structure(repo: Path, seq: str, to_day: np.ndarray | None, step: int = 2):
    z = np.load(repo / f"data/super4dr_bag/{seq}/lidar_imu.npz")
    T = np.load(repo / f"outputs/phase65/ref_{seq}.npz")["T"].copy()
    if to_day is not None:
        T = np.einsum("nij,njk->nik", to_day, T)
    out = []
    for f in range(0, len(T), step):
        X = z["lid_pts"][z["lid_off"][f] : z["lid_off"][f + 1]].astype(np.float64)
        Xc = X @ R_CAN.T                                           # canonical sensor frame: x forward, y left, z up
        keep = (Xc[:, 2] >= BAND[0]) & (Xc[:, 2] <= BAND[1])
        W = X[keep] @ T[f, :3, :3].T + T[f, :3, 3]
        out.append(W[:, :2])
    return voxels(np.concatenate(out))


def night_to_day_per_scan(repo: Path, night: str):
    z = np.load(repo / f"outputs/phase65/night_to_day_{night}.npz")
    win, T = z["win"], z["T"]
    n = len(np.load(repo / f"outputs/phase65/ref_{night}.npz")["T"])
    ok = np.nonzero(win[:, 2] >= MIN_FIT)[0]
    if len(ok) == 0:
        raise RuntimeError("no night window registers into the day map")
    centre = (win[ok, 0] + win[ok, 1]) / 2
    per = np.empty((n, 4, 4))
    for f in range(n):
        per[f] = T[ok[np.argmin(abs(centre - f))]]
    return per, {"accepted_windows": int(len(ok)), "windows": int(len(win)), "scan_range_registered": [int(win[ok, 0].min()), int(win[ok, 1].max())]}


# ---------- scoring ----------
def fscore(radar_vox: np.ndarray, ref_vox: np.ndarray, cover: np.ndarray, tau: float):
    tr, tp = cKDTree(ref_vox), cKDTree(radar_vox)
    prec = float((tr.query(radar_vox)[0] < tau).mean())
    inside = cover
    rec = float((tp.query(ref_vox[inside])[0] < tau).mean()) if inside.any() else float("nan")
    f = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return {"precision": round(prec, 3), "recall": round(rec, 3), "fscore": round(f, 3)}


def ate(est_xy: np.ndarray, ref_xy: np.ndarray):
    R, t = umeyama2d(est_xy, ref_xy)
    d = apply(R, t, est_xy) - ref_xy
    return float(np.sqrt((d**2).sum(1).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--day", required=True)
    ap.add_argument("--night", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/phase65"))
    ap.add_argument("--ref-day", default=None, help="sequence whose LiDAR reference scores session A (default: its name)")
    ap.add_argument("--ref-night", default=None, help="sequence whose LiDAR reference scores session B (default: its name)")
    ap.add_argument("--accept", choices=("phase6", "consensus", "multihyp"), default="phase6", help="association acceptance rule, see fuse_pair")
    ap.add_argument("--min-support", type=int, default=MIN_SUPPORT, help="edges that must agree on the placement (default: the Phase 6 value; lowering it is a SENSITIVITY test, not a new default)")
    ap.add_argument("--vote-tol-m", type=float, default=10.0, help="(multihyp) agreement tolerance of the placement vote; 30 m / 15 deg was the Phase 6 value (ablation)")
    ap.add_argument("--vote-tol-deg", type=float, default=8.0)
    ap.add_argument("--world-field", action="store_true", help="the Phase 6 drift field (a heading correction rotates a session about the WORLD ORIGIN); default: the local field, about each keyframe (core/consensus/drift_field.py apply_field local=True)")
    ap.add_argument("--same-world", action="store_true", help="the two sessions are cut from ONE recording (pseudo-agents): same reference world, no night -> day registration")
    a = ap.parse_args()
    repo = a.repo.resolve()
    refd, refn = a.ref_day or a.day, a.ref_night or a.night
    SA, SB, Pb, Pf, info = fuse_pair(a.cache, a.day, a.night, accept=a.accept, min_support=a.min_support, local_field=not a.world_field, vote_tol=(a.vote_tol_m, a.vote_tol_deg))
    print(json.dumps(info), flush=True)
    if a.same_world:
        to_day, reg = None, {"same_world": True}
    else:
        to_day, reg = night_to_day_per_scan(repo, a.night)
    info["night_registration"] = reg
    tA, tB = SA["frames"]["t"], SB["frames"]["t"]
    refA = ref_pose_at(repo, refd, tA)
    refB = ref_pose_at(repo, refn, tB, to_day)
    # odometry-frame transforms (identity), placement and fused
    ident = lambda S: np.zeros((len(S["frames"]["t"]), 3))
    sources = {"odometry": (ident(SA), ident(SB))}
    P0 = [SA["pose"], SB["pose"]]
    if Pb is not None:
        sources["placement"] = (frame_transforms(SA, Pb[0]), frame_transforms(SB, Pb[1]))
    if Pf is not None:
        sources["fused"] = (frame_transforms(SA, Pf[0]), frame_transforms(SB, Pf[1]))
    world = {k: (radar_world(SA, g[0]), radar_world(SB, g[1])) for k, g in sources.items()}
    # oracle radar maps (reference poses): what each session's radar can see
    def oracle(S, ref):
        fr = S["frames"]
        G = np.stack([compose(ref[f], inverse(np.array([fr["p"][f][0], fr["p"][f][1], np.arctan2(fr["R"][f][1, 0], fr["R"][f][0, 0])]))) for f in range(len(fr["R"]))])
        return radar_world(S, G)[0]
    orA, orB = voxels(oracle(SA, refA)), voxels(oracle(SB, refB))
    ref_vox = lidar_structure(repo, refd, None) if (a.same_world and refd == refn) else np.unique(np.concatenate([lidar_structure(repo, refd, None), lidar_structure(repo, refn, to_day)]), axis=0)
    treeA, treeB = cKDTree(orA), cKDTree(orB)
    dA, dB = treeA.query(ref_vox)[0], treeB.query(ref_vox)[0]
    cover_union, cover_overlap = (dA < COVER_M) | (dB < COVER_M), (dA < COVER_M) & (dB < COVER_M)
    info["reference_voxels"] = {"all": int(len(ref_vox)), "union_coverage": int(cover_union.sum()), "overlap_coverage": int(cover_overlap.sum())}
    res = {"info": info, "ate_m": {}, "fscore": {}, "fscore_per_session": {}}
    # ATE: odometry aligned per session; placement / fused with ONE alignment for the pair
    res["ate_m"]["odometry (each session aligned to its own reference)"] = {a.day: round(ate(world["odometry"][0][1], refA[:, :2]), 2), a.night: round(ate(world["odometry"][1][1], refB[:, :2]), 2)}
    for k in sources:
        if k == "odometry":
            continue
        pa, pb = world[k][0][1], world[k][1][1]
        R, t = umeyama2d(np.concatenate([pa, pb]), np.concatenate([refA[:, :2], refB[:, :2]]))
        res["ate_m"][f"{k} (one joint alignment)"] = {a.day: round(float(np.sqrt(((apply(R, t, pa) - refA[:, :2]) ** 2).sum(1).mean())), 2), a.night: round(float(np.sqrt(((apply(R, t, pb) - refB[:, :2]) ** 2).sum(1).mean())), 2)}
    # maps
    maps = {}
    Ra, ta = umeyama2d(world["odometry"][0][1], refA[:, :2])
    Rb, tb = umeyama2d(world["odometry"][1][1], refB[:, :2])
    maps[f"{a.day} alone"] = voxels(apply(Ra, ta, world["odometry"][0][0]))
    maps[f"{a.night} alone"] = voxels(apply(Rb, tb, world["odometry"][1][0]))
    for k in sources:
        if k == "odometry":
            continue
        pa, pb = world[k][0][1], world[k][1][1]
        R, t = umeyama2d(np.concatenate([pa, pb]), np.concatenate([refA[:, :2], refB[:, :2]]))
        maps[f"{k}: {a.day} + {a.night}"] = voxels(apply(R, t, np.concatenate([world[k][0][0], world[k][1][0]])))
        # each session's OWN map under the same alignment: the union F-score rewards two maps that sit slightly apart (a wider band covers more reference voxels) and penalises two that coincide, so it cannot judge
        # a fusion; the per-session score does not depend on how the sessions overlap (measured 2026-12-04: field-of-view library union 0.638 -> 0.616 while A 0.538 -> 0.549 and B 0.506 -> 0.510)
        res["fscore_per_session"][k] = {a.day: fscore(voxels(apply(R, t, world[k][0][0])), ref_vox, cover_union, 1.0), a.night: fscore(voxels(apply(R, t, world[k][1][0])), ref_vox, cover_union, 1.0)}
    if a.same_world:                                              # baseline: concatenation without any registration (each agent keeps its own odometry frame; one alignment, A's, applied to both)
        maps["naive concatenation (own frames, A's alignment)"] = voxels(np.concatenate([apply(Ra, ta, world["odometry"][0][0]), apply(Ra, ta, world["odometry"][1][0])]))
    maps["oracle (reference poses): both sessions"] = np.unique(np.concatenate([orA, orB]), axis=0)
    for region, cover in (("union", cover_union), ("overlap", cover_overlap)):
        res["fscore"][region] = {}
        for name, mv in maps.items():
            res["fscore"][region][name] = {f"tau{t}": fscore(mv, ref_vox, cover, t) for t in TAUS}
    fk = [k for k in maps if k.startswith("fused")]
    if fk:
        near = lambda M: cKDTree(M).query(ref_vox)[0] < 1.0
        single = near(maps[f"{a.day} alone"]) | near(maps[f"{a.night} alone"])
        fus = near(maps[fk[0]])
        c = cover_union
        res["structure_share_within_1m"] = {"covered_by_a_single_session": round(float(single[c].mean()), 3), "covered_by_fused": round(float(fus[c].mean()), 3), "covered_ONLY_by_fused": round(float((fus & ~single)[c].mean()), 3),
                                              "covered_by_a_single_session_but_NOT_by_fused": round(float((single & ~fus)[c].mean()), 3)}
    a.out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.day}__{a.night}"
    (a.out / f"killer_demo_{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez(a.out / f"killer_demo_{tag}_maps.npz", ref=ref_vox, cover_union=cover_union, cover_overlap=cover_overlap, **{k.replace(" ", "_").replace(":", ""): v for k, v in maps.items()}, refA=refA, refB=refB,
             **{f"pos_{k}_{i}": world[k][i][1] for k in world for i in (0, 1)})
    print(json.dumps(res["ate_m"], indent=1))
    if "structure_share_within_1m" in res:
        print("structure share (reference voxels in the union coverage within 1 m of a map):", json.dumps(res["structure_share_within_1m"]))
    for region in ("union", "overlap"):
        print(f"--- F-score vs the LiDAR reference, {region} (tau 1 m / 2 m)")
        for name in maps:
            r1, r2 = res["fscore"][region][name]["tau1.0"], res["fscore"][region][name]["tau2.0"]
            print(f"   {name:46s} F {r1['fscore']:.3f} (P {r1['precision']:.2f} R {r1['recall']:.2f}) | F@2 m {r2['fscore']:.3f}")


if __name__ == "__main__":
    main()
