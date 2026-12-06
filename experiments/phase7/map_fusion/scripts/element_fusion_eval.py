"""Phase 7 ablations (a), (c), (d): map ELEMENTS (clusters) of two sessions fused at the element level, scored against the LiDAR reference of the killer demo (the reference is a scoring input only).

Common input = the final pipeline of the killer demo (killer_demo.fuse_pair: ring retrieval, verification, multi-hypothesis placement, drift-field fusion); the fused poses place every frame.
Elements:  persistent clusters (core.clusters.persistent: K = 5 strided frames, HDBSCAN 10/5, persistence >= 0.4)   |   per-frame DBSCAN clusters (ablation (a)).  Frames are strided by STRIDE.
Matching:  centroid distance < 2 m and persistence > 0.4 in the common frame, one to one (core.fusion.cluster_matching, tier B: no descriptor term; the placement is already fixed by the pipeline).
Fusion rules (each cluster's member points are moved by the shift of its centroid):
  none               elements placed with the fused poses, no element-level fusion (control)
  uniform            matched clusters -> mean of the two centroids                                                    (ablation (d): no FIM)
  fim_meas           information-weighted mean, covariance = radar measurement noise of the points (RCS dependent) / persistence   (core.uncertainty.radar_fim)
  fim_pose           fim_meas + the pose uncertainty carried to the element (random walk from the nearest accepted edge, lever arm)   (core.uncertainty.propagation)
  nn5cm              per-Gaussian merge (ablation (c)): every point of A with a point of B within 5 cm and vice versa is replaced by the pair mean; no clusters involved
Scores (tau 1 m, 0.5 m voxels, as the killer demo): per-session precision / recall / F, union F; cross-session agreement (share of A's points within 1 m of a B point, among those with a B point within 10 m);
element counts.  Same seeds, no tuning on the reference.

usage (repo root): PYTHONPATH=. python experiments/phase7/map_fusion/scripts/element_fusion_eval.py --pair library_dn --work outputs/phase7/regenerate/work
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from core.clusters.per_frame import frame_clusters
from core.clusters.persistent import persistent_clusters
from core.fusion.cluster_fusion import fused_shifts
from core.fusion.cluster_matching import ClusterSet, match_clusters
from core.uncertainty.propagation import lever_arm_covariance, pose_sigma_from_anchors
from core.uncertainty.radar_fim import RadarNoise, cluster_covariance, point_covariances

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STRIDE, K = 3, 5
PAIRS = {  # name -> (cache subdir, day, night, ref_day, ref_night, same_world)
    "library_dn": ("superdr_gyrovel2", "library", "library_night", None, None, False),
    "canteen_dn": ("superdr_gyrovel2", "canteen", "canteen_night", None, None, False),
    "fov_library": ("fov_vel2/library", "library_A", "library_B", "library", "library", True),
    "fov_canteen": ("fov_vel2/canteen", "canteen_A", "canteen_B", "canteen", "canteen", True),
}


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


kd = _load(ROOT / "experiments/phase65/killer_demo.py", "killer_demo")


def session_elements(S, G, kind, anchors, noise):
    """-> dict of arrays: pts [n,2] placed member points, owner [n] element id; per element: cent [E,2], pers [E], cov_meas [E,2,2], cov_pose [E,2,2], plus counts"""
    fr = S["frames"]
    n_kf = len(S["pose"])
    kf_t = S["t"]
    s_p, s_h = pose_sigma_from_anchors(n_kf, anchors, (0.141, np.radians(0.578)), (1.39, np.radians(0.91)))
    frames = np.arange(0, len(fr["R"]) - K * STRIDE, STRIDE)
    out = dict(pts=[], owner=[], cent=[], pers=[], cov_meas=[], cov_pose=[])
    e = 0


    def element(Q, F_, m, pers):
        """Q [n,5] sensor-frame points, F_ [n] frame of each point, m member indices"""
        nonlocal e
        xy = np.empty((len(m), 2))
        covs = np.empty((len(m), 3, 3))
        sc = point_covariances(Q[m, :3], Q[m, 3], noise)
        for ii, (q, f) in enumerate(zip(Q[m], F_[m])):
            w = q[:3] @ fr["R"][f].T + fr["p"][f]
            xy[ii] = kd.place_xy(w[None, :2], G[f])[0]
            c, s = np.cos(G[f][2]), np.sin(G[f][2])
            Rw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ fr["R"][f]
            covs[ii] = Rw @ sc[ii] @ Rw.T
        cent = xy.mean(0)
        f0 = int(np.median(F_[m]))
        k0 = int(np.clip(np.searchsorted(kf_t, fr["t"][f0]), 0, n_kf - 1))
        pos = kd.place_xy(fr["p"][f0][None, :2], G[f0])[0]
        cm = cluster_covariance(covs, pers, noise)[:2, :2]
        cp = lever_arm_covariance(float(s_p[k0]), float(s_h[k0]), cent - pos)
        out["pts"].append(xy); out["owner"].append(np.full(len(m), e)); out["cent"].append(cent); out["pers"].append(pers); out["cov_meas"].append(cm); out["cov_pose"].append(cp)
        e += 1

    for f0 in (frames[::K] if kind == "persistent" else frames):
        fids = [f0 + i * STRIDE for i in range(K)] if kind == "persistent" else [f0]
        Qs = []
        for f in fids:
            Q = fr["pts"][fr["off"][f]:fr["off"][f + 1]]
            Qs.append(Q[(Q[:, 2] >= kd.BAND[0]) & (Q[:, 2] <= kd.BAND[1])])
        if kind == "persistent":
            poses = []
            for f in fids:
                T = np.eye(4); T[:3, :3], T[:3, 3] = fr["R"][f], fr["p"][f]
                poses.append(T)
            cl = persistent_clusters(Qs, poses)
            Q = np.concatenate(Qs)
            F_ = np.repeat(fids, [len(q) for q in Qs])
            for c in cl:
                element(Q, F_, c.members, c.persistence)
        else:
            for c in frame_clusters(Qs[0][:, :3]):
                element(Qs[0], np.full(len(Qs[0]), fids[0]), c.members, 1.0)
    out = {k: (np.concatenate(v) if k in ("pts", "owner") else np.array(v)) for k, v in out.items()}
    out["n_elements"] = e
    return out


def apply_shift(E, shift):
    return E["pts"] + shift[E["owner"]]


def nn_merge(PA, PB, tol=0.05):
    PA, PB = PA.copy(), PB.copy()
    d, j = cKDTree(PB).query(PA, distance_upper_bound=tol)
    m = np.isfinite(d)
    mid = 0.5 * (PA[m] + PB[j[m]])
    PA[m], PB[j[m]] = mid, mid
    return PA, PB, int(m.sum())


def agreement(MA, MB):
    d, _ = cKDTree(MB).query(MA)
    near = d < 10.0
    return round(float((d[near] < 1.0).mean()), 3) if near.any() else float("nan")


def run_pair(repo: Path, work: Path, name: str, kinds, noise):
    sub, day, night, rd, rn, same = PAIRS[name]
    cache = work / sub
    SA, SB, Pb, Pf, info = kd.fuse_pair(cache, day, night, accept="multihyp")
    refd, refn = rd or day, rn or night
    to_day = None if same else kd.night_to_day_per_scan(repo, night)[0]
    refA, refB = kd.ref_pose_at(repo, refd, SA["frames"]["t"]), kd.ref_pose_at(repo, refn, SB["frames"]["t"], to_day)
    GA, GB = kd.frame_transforms(SA, Pf[0]), kd.frame_transforms(SB, Pf[1])
    anch = [np.array(sorted({e[1] for e in info["edge_list"] if e[0] == s} | {e[3] for e in info["edge_list"] if e[2] == s})) for s in (0, 1)]
    # alignment: ONE joint rigid alignment of the fused poses to the reference, as the killer demo
    posA = np.array([kd.place_xy(SA["frames"]["p"][f][None, :2], GA[f])[0] for f in range(len(GA))])
    posB = np.array([kd.place_xy(SB["frames"]["p"][f][None, :2], GB[f])[0] for f in range(len(GB))])
    R, t = kd.umeyama2d(np.concatenate([posA, posB]), np.concatenate([refA[:, :2], refB[:, :2]]))
    def oracle(S, ref):
        fr = S["frames"]
        Go = np.stack([kd.compose(ref[f], kd.inverse(np.array([fr["p"][f][0], fr["p"][f][1], np.arctan2(fr["R"][f][1, 0], fr["R"][f][0, 0])]))) for f in range(len(fr["R"]))])
        return kd.radar_world(S, Go)[0]
    orA, orB = kd.voxels(oracle(SA, refA)), kd.voxels(oracle(SB, refB))
    ref_vox = kd.lidar_structure(repo, refd, None) if same else np.unique(np.concatenate([kd.lidar_structure(repo, refd, None), kd.lidar_structure(repo, refn, to_day)]), axis=0)
    cover = (cKDTree(orA).query(ref_vox)[0] < kd.COVER_M) | (cKDTree(orB).query(ref_vox)[0] < kd.COVER_M)
    sc = lambda M: kd.fscore(kd.voxels(kd.apply(R, t, M)), ref_vox, cover, 1.0)
    res = {"pair": name, "info": {k: info[k] for k in ("accepted_edges", "placement_support_edges", "edges_consistent_with_placement") if k in info}}
    for kind in kinds:
        EA, EB = session_elements(SA, GA, kind, anch[0], noise), session_elements(SB, GB, kind, anch[1], noise)
        cs = lambda E: ClusterSet(E["cent"], np.zeros((len(E["cent"]), 1)), E["pers"])
        matches = match_clusters(cs(EA), cs(EB), np.eye(3), tier="B")
        rows = {"elements": [EA["n_elements"], EB["n_elements"]], "matched": int(len(matches)), "points": [int(len(EA["pts"])), int(len(EB["pts"]))]}
        maps = {}
        zero = lambda E: np.zeros((E["n_elements"], 2))
        maps["none"] = (EA["pts"], EB["pts"])
        for rule, covf in (("uniform", None), ("fim_meas", lambda E: E["cov_meas"]), ("fim_pose", lambda E: E["cov_meas"] + E["cov_pose"])):
            if len(matches):
                sa, sb = fused_shifts(EA["cent"], covf(EA) if covf else None, EB["cent"], covf(EB) if covf else None, matches, "uniform" if covf is None else "fim")
            else:
                sa, sb = zero(EA), zero(EB)
            maps[rule] = (apply_shift(EA, sa), apply_shift(EB, sb))
        a5, b5, n5 = nn_merge(EA["pts"], EB["pts"])
        maps["nn5cm"] = (a5, b5)
        rows["nn5cm_merged_points"] = n5
        for rule, (MA, MB) in maps.items():
            rows[rule] = {"A": sc(MA), "B": sc(MB), "union": sc(np.concatenate([MA, MB])), "agreement_within_1m": agreement(kd.apply(R, t, MA), kd.apply(R, t, MB))}
        res[kind] = rows
        print(json.dumps({name: {kind: {k: (v if not isinstance(v, dict) else {kk: (vv["fscore"] if isinstance(vv, dict) else vv) for kk, vv in v.items()}) for k, v in rows.items()}}}), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--work", type=Path, default=Path("outputs/phase7/regenerate/work"))
    ap.add_argument("--pair", nargs="+", default=list(PAIRS))
    ap.add_argument("--kinds", nargs="+", default=["persistent", "per_frame"])
    ap.add_argument("--noise", choices=("calibrated", "uniform"), default="calibrated")
    ap.add_argument("--out", type=Path, default=Path("outputs/phase7/map_fusion/results"))
    a = ap.parse_args()
    noise = RadarNoise() if a.noise == "calibrated" else RadarNoise(sigma_r=(0.1,) * 3, sigma_t=(0.1,) * 3)
    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.pair:
        r = run_pair(a.repo.resolve(), a.work, p, a.kinds, noise)
        (a.out / f"element_fusion_{p}.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
