"""Phase 1.5 trajectory overlap audit (GUIDELINE §6 Phase 1.5).

Design: docs/design/fov_geometry.md, docs/design/multisession_eval_protocol.md.
Config: experiments/configs/overlap_audit.yaml.

Usage:
  python scripts/trajectory_overlap_matrix.py --dataset ntu4dradlm --data-root data/ntu4dradlm

Outputs:
  outputs/overlap_matrix/<dataset>.json         all numbers, both directions per pair
  outputs/overlap_matrix/<dataset>_<A>_<B>.png  per-pair visualization
  outputs/overlap_matrix/<dataset>_alignment.png GPS vs aligned reference, per trajectory
  experiments/configs/multisession_candidates.yaml  admitted pairs (with --write-candidates)

Evaluation only: reference poses and GPS select experiments; they never reach the method.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.geom.fov import FovCone, wrap_angle  # noqa: E402
from core.geom.trajectory_overlap import (  # noqa: E402
    common_grid,
    coverage_grid,
    directional_overlap,
    shared_coverage,
    fit_se2,
    geodetic_to_enu,
    interp_positions,
    keyframes_by_distance,
    yaw_from_quat_xyzw,
)
from core.pipeline.datasets.reference import GpsTrack, read_gt_odom, read_ntu_gps  # noqa: E402


class AuditError(RuntimeError):
    pass


def git_sha() -> str:
    root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.call(
            [
                "git",
                "-C",
                str(root),
                "diff",
                "--quiet",
                "HEAD",
                "--",
                "core",
                "scripts",
                "experiments/configs/overlap_audit.yaml",
            ]
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def load_gps_cached(traj_dir: Path, cache_dir: Path) -> GpsTrack:
    """GPS reading scans whole bags; cache it keyed on bag names, sizes and mtimes."""
    bags = sorted(traj_dir.glob("*.bag"))
    key = [(b.name, b.stat().st_size, int(b.stat().st_mtime)) for b in bags]
    cache = cache_dir / f"{traj_dir.name}_gps.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if json.loads(str(z["key"])) == [list(k) for k in key]:
            return GpsTrack(t=z["t"], lat=z["lat"], lon=z["lon"], alt=z["alt"], status=z["status"])
    g = read_ntu_gps(traj_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, key=json.dumps(key), t=g.t, lat=g.lat, lon=g.lon, alt=g.alt, status=g.status)
    return g


def prepare_ntu_trajectory(name: str, root: Path, gps: GpsTrack, origin, cfg: dict) -> dict:
    """Align one trajectory's gt_odom to GPS ENU; run validity checks; build keyframes."""
    al = cfg["alignment"]
    ref = read_gt_odom(root / name / "gt_odom.txt")
    ok = gps.status >= al["min_gps_status"]
    if ok.sum() < 10:
        raise AuditError(f"{name}: only {int(ok.sum())} valid GPS fixes")
    enu = geodetic_to_enu(gps.lat[ok], gps.lon[ok], gps.alt[ok], *origin)[:, :2]
    ref_xy_at_gps, valid = interp_positions(
        gps.t[ok], ref.t, ref.xyz[:, :2], al["max_interp_gap_s"]
    )
    if valid.sum() < 10:
        raise AuditError(f"{name}: only {int(valid.sum())} GPS fixes fall inside gt_odom time span")
    fit = fit_se2(ref_xy_at_gps[valid], enu[valid])
    res = fit.residuals
    med_res = float(np.median(res))

    yaw = yaw_from_quat_xyzw(ref.quat_xyzw)
    kf = keyframes_by_distance(ref.xyz[:, :2], cfg["keyframe_spacing_m"])
    # Yaw sanity in the gt_odom frame itself (independent of GPS): heading vs motion.
    step = np.diff(ref.xyz[kf, :2], axis=0)
    moving = np.hypot(step[:, 0], step[:, 1]) >= al["yaw_check_min_step_m"]
    motion_dir = np.arctan2(step[:, 1], step[:, 0])
    yaw_err = np.abs(wrap_angle(yaw[kf[:-1]] - motion_dir))[moving]
    yaw_med_deg = float(np.degrees(np.median(yaw_err)))

    xy_aligned = fit.apply(ref.xyz[:, :2])
    path_len = float(np.hypot(*np.diff(ref.xyz[:, :2], axis=0).T).sum())
    gt_ok = med_res <= al["max_median_residual_m"]
    if gt_ok:
        pose_source = "gt_odom aligned SE(2) to GPS ENU"
        poses = np.c_[xy_aligned[kf], wrap_angle(yaw[kf] + fit.theta)]
        track_xy = xy_aligned
    else:
        # fov_geometry.md decision 3b: gt_odom shape disagrees with GPS, so the audit
        # places this session by GPS alone; heading = direction of travel to the next
        # keyframe (valid proxy: yaw-vs-motion check above). Flagged for scoring.
        pose_source = (
            "GPS ENU keyframes, heading from direction of travel (gt_odom failed alignment)"
        )
        kg = keyframes_by_distance(enu, cfg["keyframe_spacing_m"])
        if len(kg) < 2:
            raise AuditError(f"{name}: GPS track too short for keyframes")
        d = np.diff(enu[kg], axis=0)
        head = np.arctan2(d[:, 1], d[:, 0])
        poses = np.c_[enu[kg], np.r_[head, head[-1]]]
        track_xy = enu
        kf = kg
    info = {
        "n_reference_poses": int(len(ref.t)),
        "n_gps_fixes": int(len(gps.t)),
        "n_gps_valid": int(ok.sum()),
        "n_gps_used_for_alignment": int(valid.sum()),
        "alignment_theta_deg": float(np.degrees(fit.theta)),
        "alignment_residual_m": {
            "median": med_res,
            "p95": float(np.percentile(res, 95)),
            "max": float(res.max()),
        },
        "yaw_vs_motion_median_deg": yaw_med_deg,
        "n_keyframes": int(len(kf)),
        "path_length_m": path_len,
        "pose_source": pose_source,
        "gt_odom_reliable_for_scoring": bool(gt_ok),
    }
    warnings = []
    if not gt_ok:
        warnings.append(
            f"median GPS alignment residual {med_res:.2f} m > {al['max_median_residual_m']}: "
            "audit uses GPS poses; do not use this gt_odom for cross-session scoring"
        )
    info["warnings"] = warnings
    problems = []  # fatal: trajectory excluded from the audit
    if yaw_med_deg > al["max_yaw_motion_deg"]:
        problems.append(
            f"gt_odom yaw disagrees with direction of motion (median {yaw_med_deg:.1f} deg > "
            f"{al['max_yaw_motion_deg']}); body frame may not be x-forward/z-up"
        )
    info["problems"] = problems
    return {
        "info": info,
        "poses": poses,
        "gps_enu": enu,
        "aligned_xy": xy_aligned,
        "track_xy": track_xy,
    }


def heading_summary(delta: np.ndarray, mask: np.ndarray) -> dict:
    d = np.degrees(np.abs(delta[mask]))
    if len(d) == 0:
        return {"same_direction_frac": None, "opposite_frac": None, "crossing_frac": None}
    return {
        "same_direction_frac": float((d < 45).mean()),
        "opposite_frac": float((d > 135).mean()),
        "crossing_frac": float(((d >= 45) & (d <= 135)).mean()),
    }


def direction_record(r, radius: float, gates: dict) -> dict:
    over = r.nn_dist <= radius
    return {
        "n_keyframes": r.n_keyframes_a,
        "n_overlapping_keyframes": int(over.sum()),
        "spatial_overlap": r.spatial,
        "median_shared_fov": None if np.isnan(r.median_shared_fov) else r.median_shared_fov,
        "median_nn_dist_m_overlapping": float(np.median(r.nn_dist[over])) if over.any() else None,
        "heading_delta": heading_summary(r.heading_delta, over),
        "passes": r.passes(gates["min_spatial_overlap"], gates["min_median_shared_fov"]),
        "score": r.spatial * (0.0 if np.isnan(r.median_shared_fov) else r.median_shared_fov),
    }


def plot_pair(path: Path, a: str, b: str, ta: dict, tb: dict, rab, rba, radius: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    for k, (name, t, r) in enumerate([(a, ta, rab), (b, tb, rba)]):
        other = tb if t is ta else ta
        axk = ax[k]
        axk.plot(
            other["track_xy"][:, 0],
            other["track_xy"][:, 1],
            color="0.75",
            lw=1,
            label="other session",
        )
        p = t["poses"]
        over = r.nn_dist <= radius
        axk.scatter(
            p[~over, 0], p[~over, 1], s=2, color="0.4", label=f"{name}: no B within {radius:g} m"
        )
        sc = axk.scatter(
            p[over, 0], p[over, 1], s=4, c=r.shared_fov[over], cmap="viridis", vmin=0, vmax=1
        )
        fig.colorbar(sc, ax=axk, label="shared FOV fraction")
        axk.set_title(
            f"{name} -> other: spatial {r.spatial:.2f}, median FOV {r.median_shared_fov:.2f}"
        )
        axk.set_aspect("equal")
        axk.set_xlabel("East (m)")
        axk.set_ylabel("North (m)")
        axk.legend(loc="lower left", fontsize=7)
    for name, r in [(a, rab), (b, rba)]:
        over = r.nn_dist <= radius
        ax[2].hist(
            np.degrees(np.abs(r.heading_delta[over])),
            bins=36,
            range=(0, 180),
            alpha=0.5,
            label=name,
        )
    ax[2].set_xlabel("|heading delta| at overlapping keyframes (deg)")
    ax[2].set_ylabel("keyframes")
    ax[2].legend()
    fig.suptitle(f"{a} <-> {b} (GPS ENU, audit only)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_alignment(path: Path, trajs: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, len(trajs), figsize=(6 * len(trajs), 6), squeeze=False)
    for axk, (name, t) in zip(axs[0], trajs.items()):
        axk.plot(
            t["gps_enu"][:, 0], t["gps_enu"][:, 1], ".", ms=1, color="tab:red", label="GPS fix"
        )
        axk.plot(
            t["aligned_xy"][:, 0],
            t["aligned_xy"][:, 1],
            lw=0.8,
            color="tab:blue",
            label="gt_odom aligned",
        )
        r = t["info"]["alignment_residual_m"]
        axk.set_title(f"{name}: residual median {r['median']:.2f} m, p95 {r['p95']:.2f} m")
        axk.set_aspect("equal")
        axk.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", required=True, choices=["ntu4dradlm"])
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=Path("experiments/configs/overlap_audit.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/overlap_matrix"))
    ap.add_argument(
        "--write-candidates",
        type=Path,
        default=None,
        help="write admitted pairs here (e.g. experiments/configs/multisession_candidates.yaml)",
    )
    a = ap.parse_args()

    cfg = yaml.safe_load(a.config.read_text())
    dcfg = cfg["datasets"][a.dataset]
    gates = cfg["gates"]
    cone = FovCone(hfov_rad=np.deg2rad(cfg["fov"]["hfov_deg"]), r_max=float(dcfg["r_max_m"]))
    radius = float(gates["spatial_radius_m"])
    names = sorted(dcfg["trajectories"])
    a.out_dir.mkdir(parents=True, exist_ok=True)

    gps = {n: load_gps_cached(a.data_root / n, a.out_dir / "cache") for n in names}
    g0 = gps[names[0]]
    i0 = int(np.flatnonzero(g0.status >= cfg["alignment"]["min_gps_status"])[0])
    origin = (float(g0.lat[i0]), float(g0.lon[i0]), float(g0.alt[i0]))

    trajs = {n: prepare_ntu_trajectory(n, a.data_root, gps[n], origin, cfg) for n in names}
    for n, t in trajs.items():
        i = t["info"]
        print(
            f"{n}: {i['n_keyframes']} keyframes over {i['path_length_m']:.0f} m; GPS {i['n_gps_valid']}/"
            f"{i['n_gps_fixes']} valid; residual median {i['alignment_residual_m']['median']:.2f} m "
            f"p95 {i['alignment_residual_m']['p95']:.2f}; yaw-vs-motion median {i['yaw_vs_motion_median_deg']:.1f} deg"
        )
        for p in i["warnings"]:
            print(f"  WARNING: {p}")
        for p in i["problems"]:
            print(f"  PROBLEM (excluded): {p}")
    plot_alignment(a.out_dir / f"{a.dataset}_alignment.png", trajs)

    usable = [n for n in names if not trajs[n]["info"]["problems"]]
    # Area coverage (fov_geometry.md decision 7, ADR 0007): at R_max and a short range.
    ccfg = cfg["coverage"]
    grid_m = cfg["fov"]["grid_m"]
    ranges = {"r_max": float(dcfg["r_max_m"]), "robust": float(ccfg["robustness_r_max_m"])}
    covs = {}
    for key, r in ranges.items():
        c = FovCone(hfov_rad=cone.hfov_rad, r_max=r)
        org, shp = common_grid([trajs[n]["poses"] for n in usable], r, grid_m)
        covs[key] = {n: coverage_grid(trajs[n]["poses"], c, grid_m, org, shp) for n in usable}
        for n in usable:
            trajs[n]["info"][f"observed_area_km2_{key}_{r:g}m"] = covs[key][n].area_m2 / 1e6

    def tier_b_ok(cd: dict) -> bool:
        return (
            all(cd[k]["shared_area"] >= ccfg["min_shared_area"] for k in ranges)
            and cd["r_max"]["same_side"] is not None
            and cd["r_max"]["same_side"] < ccfg["max_same_side_fraction"]
        )

    pairs = []
    for x, y in itertools.combinations(usable, 2):
        rxy = directional_overlap(
            trajs[x]["poses"], trajs[y]["poses"], radius, cone, cfg["fov"]["grid_m"]
        )
        ryx = directional_overlap(
            trajs[y]["poses"], trajs[x]["poses"], radius, cone, cfg["fov"]["grid_m"]
        )
        dxy, dyx = direction_record(rxy, radius, gates), direction_record(ryx, radius, gates)
        passing = [d for d in (dxy, dyx) if d["passes"]]
        cov = {
            f"{u}->{v}": {k: shared_coverage(covs[k][u], covs[k][v]) for k in ranges}
            for u, v in ((x, y), (y, x))
        }
        tier_b_dirs = [k for k, cd in cov.items() if tier_b_ok(cd)]
        tier = "A" if passing else ("B" if tier_b_dirs else None)
        rec = {
            "pair": f"{x}__{y}",
            "sessions": [x, y],
            f"{x}->{y}": dxy,
            f"{y}->{x}": dyx,
            "admitted": bool(passing),
            "admitted_strict_both_directions": len(passing) == 2,
            "passing_directions": [
                k for k, d in ((f"{x}->{y}", dxy), (f"{y}->{x}", dyx)) if d["passes"]
            ],
            "rank_score": max((d["score"] for d in passing), default=0.0),
            "area_coverage_upper_bound": cov,
            "tier": tier,
            "tier_b_directions": tier_b_dirs,
            "tier_b_score": max((cov[k]["r_max"]["shared_area"] for k in tier_b_dirs), default=0.0),
        }
        pairs.append(rec)
        png = a.out_dir / f"{a.dataset}_{x}_{y}.png"
        plot_pair(png, x, y, trajs[x], trajs[y], rxy, ryx, radius)
        print(
            f"{x}<->{y}: {x}->{y} spatial {dxy['spatial_overlap']:.3f} fov {dxy['median_shared_fov']} | "
            f"{y}->{x} spatial {dyx['spatial_overlap']:.3f} fov {dyx['median_shared_fov']} | "
            f"admitted {rec['admitted']} (strict {rec['admitted_strict_both_directions']}) "
            f"tier {tier}"
        )
        for k, cd in cov.items():
            print(
                f"    coverage {k}: "
                + "; ".join(
                    f"{rk} {ranges[rk]:g} m shared {v['shared_area']:.3f} "
                    f"(same {v['same_side']}, opposite {v['opposite_side']}, oblique {v['oblique']})"
                    for rk, v in cd.items()
                )
            )
    pairs.sort(
        key=lambda r: ({"A": 0, "B": 1}.get(r["tier"], 2), -r["rank_score"], -r["tier_b_score"])
    )
    sha = git_sha()
    out = {
        "dataset": a.dataset,
        "audit_script_git_sha": sha,
        "config": cfg,
        "shared_frame": "GPS /ublox/fix local ENU (WGS84), origin = first valid fix of " + names[0],
        "enu_origin_lat_lon_alt": origin,
        "excluded_trajectories": {
            n: trajs[n]["info"]["problems"] for n in names if trajs[n]["info"]["problems"]
        },
        "trajectories": {n: t["info"] for n, t in trajs.items()},
        "pairs": pairs,
    }
    jpath = a.out_dir / f"{a.dataset}.json"
    jpath.write_text(json.dumps(out, indent=2))
    print(f"wrote {jpath}")

    if a.write_candidates:
        admitted = [p for p in pairs if p["tier"] is not None]
        rank_in_tier: dict = {}
        for p in admitted:
            rank_in_tier[p["tier"]] = rank_in_tier.get(p["tier"], 0) + 1
            p["rank_in_tier"] = rank_in_tier[p["tier"]]
        doc = {
            "_comment": "Generated by scripts/trajectory_overlap_matrix.py. Do not hand-edit; "
            "re-run the audit. Every multi-session experiment references a pair by name.",
            "gates": gates,
            "candidates": [
                {
                    "name": f"{a.dataset}_{p['pair']}",
                    "dataset": a.dataset,
                    "sessions": p["sessions"],
                    "tier": p["tier"],
                    "tier_meaning": {
                        "A": "guideline gate: co-located viewpoints (nearest-keyframe shared FOV)",
                        "B": "reverse/oblique viewpoint: shared observed area, not same side "
                        "(ADR 0007); report separately, never pooled with tier A",
                    }[p["tier"]],
                    "rank_in_tier": p["rank_in_tier"],
                    "rank_score": round(p["rank_score"], 4),
                    "tier_b_directions": p["tier_b_directions"],
                    "area_coverage_upper_bound": {
                        d: {
                            rk: {kk: (None if vv is None else round(vv, 4)) for kk, vv in v.items()}
                            for rk, v in cd.items()
                        }
                        for d, cd in p["area_coverage_upper_bound"].items()
                    },
                    "passing_directions": p["passing_directions"],
                    "admitted_strict_both_directions": p["admitted_strict_both_directions"],
                    "overlap": {
                        d: {
                            "spatial": round(p[d]["spatial_overlap"], 4),
                            "median_shared_fov": (
                                None
                                if p[d]["median_shared_fov"] is None
                                else round(p[d]["median_shared_fov"], 4)
                            ),
                        }
                        for d in (
                            f"{p['sessions'][0]}->{p['sessions'][1]}",
                            f"{p['sessions'][1]}->{p['sessions'][0]}",
                        )
                    },
                    "pose_source_audit_only": {
                        n: trajs[n]["info"]["pose_source"] for n in p["sessions"]
                    },
                    "gt_odom_reliable_for_scoring": {
                        n: trajs[n]["info"]["gt_odom_reliable_for_scoring"] for n in p["sessions"]
                    },
                    "audit_script_git_sha": sha,
                }
                for p in admitted
            ],
        }
        a.write_candidates.parent.mkdir(parents=True, exist_ok=True)
        a.write_candidates.write_text(yaml.safe_dump(doc, sort_keys=False))
        print(f"wrote {a.write_candidates} ({len(admitted)} admitted)")


if __name__ == "__main__":
    try:
        main()
    except AuditError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
