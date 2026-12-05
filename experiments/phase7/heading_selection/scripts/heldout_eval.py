"""Phase 7, review condition 1: the FROZEN pipeline on sequences it was never developed on.

For each sequence (single session, no pair needed): the four odometry versions of experiments/phase65/radar_inertial_odometry.py
    original   IMU heading + free Doppler velocity          rio_<seq>_ahrs_free.npz
    + heading  gyro heading with the bias from the map      rio_<seq>_gyrobias_free.npz     (--velocity free --mount-tilt none)
    + prior    + ground-robot velocity prior                rio_<seq>_gyrobias_vel.npz      (--velocity prior --mount-tilt none)
    + pitch    + mounting pitch = the final pipeline        rio_<seq>_gyrobias.npz
scored against the LiDAR-odometry reference (scoring only):
    ATE         horizontal and 3-D, one rigid alignment (Umeyama)
    map F       the per-session map F-score of the Phase 6.5 protocol: BEV voxels 0.5 m, sensor-relative height band, tau 1 m, recall counted where the oracle map (radar placed with the reference poses) is within 12 m
    local F     precision / recall / F of the +-60 s local map over 100 frames of the run, and the chance precision (the same map shifted 6 m)  (experiments/phase7/figure_real_frame.py)
No code or parameter of the pipeline is changed for these sequences; the reference is built by experiments/phase65/reference_lidar_odometry.py.

usage (torch env, repo root): PYTHONPATH=. python experiments/phase7/heading_selection/scripts/heldout_eval.py --seq building1 gym ... [--out outputs/phase7/heading_selection/results/heldout.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[4]
VERSIONS = [("original", "ahrs_free"), ("+ heading", "gyrobias_free"), ("+ prior", "gyrobias_vel"), ("+ pitch (final)", "gyrobias")]


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


frf = _load(REPO / "experiments/phase7/figure_real_frame.py", "frf")
rio, kd = frf.rio, frf.kd
from core.consensus.trajectory_pgo import compose, inverse  # noqa: E402


def ate(est, ref):
    ce, cr = est.mean(0), ref.mean(0)
    U, _, Vt = np.linalg.svd((est - ce).T @ (ref - cr))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    d = est @ R.T + (cr - R @ ce) - ref
    return float(np.sqrt((d**2).sum(1).mean()))


def build_cache(seq: str, out: Path) -> Path:
    """static-point cache (the Phase 6 layout: pts [x y z snr vr], offsets, R, p, t) from the Doppler inliers of the final odometry; one cache per version for the map score"""
    radar = np.load(REPO / f"data/super4dr_bag/{seq}/radar.npz")
    static = []
    rio.ego_velocities_prior(radar, static)
    off = np.concatenate([[0], np.cumsum([len(s) for s in static])])
    pts = np.concatenate([np.c_[s, np.zeros((len(s), 2))] for s in static]).astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    for _, tag in VERSIONS:
        z = np.load(REPO / f"outputs/phase65/rio_{seq}_{tag}.npz")
        np.savez(out / f"superdr_{seq}_{tag}_ro.npz", pts=pts, offsets=off, R=z["T"][:, :3, :3], p=z["T"][:, :3, 3], t=z["t"], v=z["v"] if "v" in z.files else np.zeros((len(z["t"]), 3)))
    return out


def evaluate(seq: str, cache_dir: Path) -> dict:
    ref_vox = kd.lidar_structure(REPO, seq, None)
    tree = cKDTree(ref_vox)
    out = {"sequence": seq, "reference_voxels": int(len(ref_vox))}
    # --- ATE
    rows = {}
    for lab, tag in VERSIONS:
        z = np.load(REPO / f"outputs/phase65/rio_{seq}_{tag}.npz")
        ref = rio.reference_at(REPO, seq, z["t"])
        ok = np.isfinite(ref[:, 0, 0])
        p, q = z["T"][ok, :3, 3], ref[ok, :3, 3]
        rows[lab] = {"horizontal_ate_m": round(ate(p[:, :2], q[:, :2]), 2), "ate_3d_m": round(ate(p, q), 2), "path_m": round(float(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1).sum()), 1)}
    out["ate"] = rows
    # --- per-session map F (whole run), the Phase 6.5 protocol
    S0 = kd.sp.session(cache_dir, f"{seq}_gyrobias")
    ref0 = kd.ref_pose_at(REPO, seq, S0["frames"]["t"])
    fr = S0["frames"]
    G = np.stack([compose(ref0[f], inverse(np.array([fr["p"][f][0], fr["p"][f][1], np.arctan2(fr["R"][f][1, 0], fr["R"][f][0, 0])]))) for f in range(len(fr["R"]))])
    w_or, _ = kd.radar_world(S0, G)
    v_or = kd.voxels(w_or)
    cover = cKDTree(v_or).query(ref_vox)[0] < kd.COVER_M
    mapf = {"oracle (reference poses)": kd.fscore(v_or, ref_vox, cover, 1.0)}
    for lab, tag in VERSIONS:
        S = kd.sp.session(cache_dir, f"{seq}_{tag}")
        w, pos = kd.radar_world(S, np.zeros((len(S["frames"]["t"]), 3)))
        rf = kd.ref_pose_at(REPO, seq, S["frames"]["t"])
        R, t = kd.umeyama2d(pos, rf[:, :2])
        mapf[lab] = kd.fscore(kd.voxels(kd.apply(R, t, w)), ref_vox, cover, 1.0)
    out["map_f_1m"] = mapf
    # --- local-map F over 100 frames, with the chance level
    caches = {tag: dict(np.load(cache_dir / f"superdr_{seq}_{tag}_ro.npz")) for _, tag in VERSIONS}
    runs = {tag: frf.Run(seq, caches[tag], tag, None) for _, tag in VERSIONS}
    final = runs["gyrobias"]
    n = len(final.t)
    acc = {lab: [] for lab, _ in VERSIONS}
    for f in np.linspace(0.05 * n, 0.95 * n, 100).astype(int):
        cov = final.oracle(f)
        for lab, tag in VERSIONS:
            m = frf.metrics(runs[tag].aligned(f), final.refp[f, :2], ref_vox, tree, cov)
            if m is not None:
                acc[lab].append((m[1.0][0], m[1.0][1], m[1.0][2], m["chance"]))
    out["local_map"] = {lab: dict(zip(("precision", "recall", "F", "chance_precision"), [round(float(x), 3) for x in np.nanmean(np.array(v), axis=0)])) for lab, v in acc.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/heldout_caches"))
    ap.add_argument("--out", type=Path, default=REPO / "outputs/phase7/heading_selection/results/heldout.json")
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for seq in a.seq:
        build_cache(seq, a.cache_dir)
        res[seq] = evaluate(seq, a.cache_dir)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
        r = res[seq]
        print(f"\n== {seq}: path {r['ate']['original']['path_m']} m")
        for lab, _ in VERSIONS:
            lm, mf = r["local_map"][lab], r["map_f_1m"][lab]
            print(f"   {lab:16s} ATE horizontal {r['ate'][lab]['horizontal_ate_m']:6.2f} m, 3-D {r['ate'][lab]['ate_3d_m']:6.2f} m | whole-run map F {mf['fscore']:.3f} (P {mf['precision']:.2f} R {mf['recall']:.2f}) | local-map F {lm['F']:.3f} (P {100*lm['precision']:.0f}% R {100*lm['recall']:.0f}%, chance P {100*lm['chance_precision']:.0f}%)", flush=True)
        print(f"   oracle map F {r['map_f_1m']['oracle (reference poses)']['fscore']:.3f}", flush=True)


if __name__ == "__main__":
    main()
