"""Phase 4: end-to-end single-session baselines on NTU4DRadLM (GUIDELINE Phase 4).

Glue of Phase 2 (radar-inertial odometry, experiments/front_end/rio.py outputs) and the evaluation: for each sequence the estimated trajectory is scored against the reference (gt_odom, scoring only) with
the Phase 2 protocol (experiments/front_end/traj_eval.py: ATE after rigid alignment, RPE over 100 radar frames, also rpg / KITTI style) and listed next to the published references quoted in LOG.md.  The first
purpose is a regression test of the glue: the numbers must equal the Phase 2 numbers logged on 2026-11-27.

usage: PYTHONPATH=. python experiments/phase4/run_single_session.py --repo . [--seq cp garden nyl loop1 loop2 loop3] --out outputs/phase4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from core.pipeline.datasets.reference import read_gt_odom

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("traj_eval", HERE.parent / "front_end/traj_eval.py")
traj_eval = importlib.util.module_from_spec(_s)
_s.loader.exec_module(traj_eval)

SEQ = ("cp", "garden", "nyl", "loop1", "loop2", "loop3")
# ATE (m) published references, as quoted in LOG.md (2026-11-26/27).  Super4DR Table III: loop2 R 1.521 m / 2.448 deg, A 38.876 m (docs/paper_notes/super4dr_equations.md); loop3 22.1, cp 1.75.
# garden / nyl: the best published method in the same table, not Super4DR itself.  loop1: no reference.
REF_ATE = {"cp": (1.75, "Super4DR"), "garden": (3.69, "gicp-lc (best baseline)"), "nyl": (7.54, "GMM (best baseline)"), "loop1": (None, "-"), "loop2": (38.876, "Super4DR"), "loop3": (22.1, "Super4DR")}
# ATE logged by Phase 2 on 2026-11-27 (the regression target of this runner)
LOGGED_ATE = {"cp": 1.0, "garden": 3.3, "nyl": 22.0, "loop1": 51.4, "loop2": 31.9, "loop3": 16.8}


def poses_of(z) -> np.ndarray:
    T = np.tile(np.eye(4), (len(z["t"]), 1, 1))
    T[:, :3, :3] = z["R"]
    T[:, :3, 3] = z["p"]
    return T


def run(repo: Path, seq: str, rio_dir: str = "outputs/front_end/rio") -> dict:
    z = np.load(repo / rio_dir / f"ntu_{seq}.npz")
    g = read_gt_odom(repo / f"data/ntu4dradlm/{seq}/gt_odom.txt")
    T_gt = traj_eval.interp_gt(g.t, g.xyz, g.quat_xyzw, z["t"])
    m = traj_eval.evaluate(poses_of(z), T_gt)
    ref, who = REF_ATE[seq]
    m.update(seq=seq, ate_logged_phase2=LOGGED_ATE[seq], ate_reference=ref, reference_is=who)
    m["ate_vs_reference"] = None if ref is None else round(m["ate_m"] / ref, 3)
    return m


def map_cp(repo: Path, rmax: float = 30.0, keep_frac: float = 0.25, voxel: float = 0.25, tau: float = 0.3) -> dict:
    """Raw radar map of cp built with (a) the reference poses, (b) the Phase 2 ESTIMATED poses (rigidly aligned to the reference over the trajectory, as in a trajectory evaluation), scored against the LiDAR
    map exactly as Phase 3 stage 1 does (F-score at tau on the points inside the camera frusta, 1-40 m).  The reference is used only for the alignment and the score."""
    import torch  # noqa: F401  (stage1 needs it)

    _t = importlib.util.spec_from_file_location("stage1", HERE.parent / "phase3/stage1.py")
    st = importlib.util.module_from_spec(_t)
    _t.loader.exec_module(st)
    from core.map_optimizer.geometry import CpRig, fscore_cd_mhd

    cp = repo / "outputs/phase3/cp"
    rig = CpRig(repo)
    z = np.load(repo / "outputs/front_end/rio/ntu_cp.npz")
    T_est = poses_of(z)
    T_ref = np.stack([rig.world_radar(t) if rig.world_radar(t) is not None else np.full((4, 4), np.nan) for t in z["t"]])
    ok = np.isfinite(T_ref).all((1, 2))
    R_a, t_a = traj_eval.umeyama_se3(T_est[ok, :3, 3], T_ref[ok, :3, 3])
    A = np.eye(4)
    A[:3, :3], A[:3, 3] = R_a, t_a
    T_aligned = A @ T_est
    (repo / "outputs/phase4").mkdir(parents=True, exist_ok=True)
    np.savez(repo / "outputs/phase4/est_poses_cp.npz", t=z["t"], T=T_aligned)
    radar = np.load(cp / "radar.npz")
    pts, off, t_r = radar["pts"], radar["off"], radar["t"]
    idx = np.clip(np.searchsorted(z["t"], t_r), 0, len(z["t"]) - 1)
    near = np.where(np.abs(z["t"][np.maximum(idx - 1, 0)] - t_r) < np.abs(z["t"][idx] - t_r), np.maximum(idx - 1, 0), idx)

    def build(pose_of):
        out, pw = [], []
        for f in range(len(t_r)):
            P = pose_of(f)
            if P is None:
                continue
            X = pts[off[f] : off[f + 1], :].astype(np.float64)
            r = np.linalg.norm(X[:, :3], axis=1)
            X = X[r <= rmax]
            out.append(X[:, :3] @ P[:3, :3].T + P[:3, 3])
            pw.append(X[:, 4])
        XYZ, PW = np.concatenate(out), np.concatenate(pw)
        kk = np.floor(XYZ / voxel).astype(np.int64)
        kk -= kk.min(0)
        key = (kk[:, 0] * (kk[:, 1].max() + 1) + kk[:, 1]) * (kk[:, 2].max() + 1) + kk[:, 2]
        order = np.argsort(-PW, kind="stable")
        _, first = np.unique(key[order], return_index=True)
        M = XYZ[order[first]]
        rng = np.random.default_rng(0)
        return M[rng.random(len(M)) < keep_frac]

    ref_map = build(lambda f: rig.world_radar(t_r[f]))
    est_map = build(lambda f: T_aligned[near[f]])
    gt = st.lidar_map(rig, cp, 0.1)
    cams, _, _ = st.cameras(rig, cp, "cuda")
    cs = [cams[i] for i in range(0, len(cams), 5)]
    gt_c = gt[st.in_frusta(gt, cs)]
    res = {}
    maps = [("reference_poses", ref_map), ("estimated_poses", est_map)]
    for name, gfile, base in (("reference_poses+ground", "ground_points.npz", ref_map), ("estimated_poses+ground", "ground_points_est.npz", est_map)):
        if (cp / gfile).exists():                                  # ground completion built with the same pose source (experiments/phase3/ground_points.py [--est-poses])
            maps.append((name, np.concatenate([base, np.load(cp / gfile)["xyz"].astype(np.float64)])))
    for name, M in maps:
        m = fscore_cd_mhd(M[st.in_frusta(M, cs)], gt_c)
        res[name] = {k: round(float(v), 4) for k, v in m.items()}
    res["alignment_rotation_deg"] = round(float(np.degrees(np.arccos(np.clip((np.trace(R_a) - 1) / 2, -1, 1)))), 2)
    res["radar_frames"] = int(len(t_r))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", nargs="+", default=list(SEQ))
    ap.add_argument("--out", type=Path, default=Path("outputs/phase4"))
    ap.add_argument("--rio-dir", default="outputs/front_end/rio", help="trajectories to score (rio.py output directory)")
    ap.add_argument("--map-cp", action="store_true", help="also build and score the cp radar map with reference vs estimated poses")
    a = ap.parse_args()
    repo = a.repo.resolve()
    rows = [run(repo, s, a.rio_dir) for s in a.seq]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "single_session_traj.json").write_text(json.dumps(rows, indent=1))
    if a.map_cp:
        mc = map_cp(repo)
        (a.out / "map_cp.json").write_text(json.dumps(mc, indent=1))
        print("cp radar map (25 %, <= 30 m, tau 0.3 m, LiDAR reference):", json.dumps(mc))
    print(f"{'seq':7s} {'frames':>6s} {'path m':>8s} {'ATE m':>8s} {'logged':>7s} {'ref':>7s} {'ATE/ref':>8s} {'RPE100 m':>9s} {'deg':>6s}  reference")
    for r in rows:
        print(f"{r['seq']:7s} {r['frames']:6d} {r['path_m']:8.0f} {r['ate_m']:8.2f} {r['ate_logged_phase2']:7.1f} {str(r['ate_reference']):>7s} {str(r['ate_vs_reference']):>8s} {r['rpe_m']:9.2f} {r['rpe_deg']:6.2f}  {r['reference_is']}")


if __name__ == "__main__":
    main()
