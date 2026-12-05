"""Phase 7 (GUIDELINE section 6): every number and figure of the Phase 6.5 results regenerated from the saved outputs of the scripts that produced them.  No number is typed in here.

Tables (written to outputs/phase7/):
  T1 odometry      : horizontal and 3-D ATE of the radar-inertial odometry, IMU heading vs gyro heading with the bias estimated from the radar map  (experiments/phase65/radar_inertial_odometry.py)
  T2 association   : accepted edges / supporting queries and whether the pair was fused, per acceptance rule                                          (experiments/phase65/killer_demo.py --accept ...)
  T3 fusion        : map F-score at 1 m against the LiDAR reference: union score and PER-SESSION score, placement vs fused, per variant
  T4 baselines     : (final pipeline) best single session, naive concatenation (field-of-view agents), rigid placement, fused, oracle (reference poses), with the ratios the guideline asks for
  T5 ablation      : the final pipeline with ONE component removed at a time (heading fix, vote association, tight vote tolerance, local drift field, the fusion step itself); per-session map F-score
                     (experiments/phase65/killer_demo.py runs in outputs/phase7/ablation/; the guideline's own ablations (clusters, mining, FIM) do not apply: those components are not in the method that works)
  T6 bandwidth     : bytes per second per session from packed messages (experiments/phase7/bytes_super4dr.py)
  T7 headroom      : per-session F of placement / fused / the same fusion with PERFECT edges / the oracle (reference poses): how much can relative inter-session edges still gain? (experiments/phase7/headroom.py)
  T8 heading ATE   : horizontal ATE of IMU heading / standard EKF / bias always / held-out selection on 16 sequences with block-bootstrap 95 % intervals and paired verdicts (heading_selection/scripts/bootstrap_ate.py)
  T9 heading map F : local-map F with intervals on 9 sequences (heading_selection/scripts/bootstrap_mapf.py)
  T10 heading choice: the heading model chosen per sequence, its bias and held-out scores (written by radar_inertial_odometry.py next to each trajectory)
Figure: per-session F-score, placement vs fused (outputs/phase7/fig_per_session_fscore.png).
Check : a reproducibility check, two independent runs of the same configuration must give identical numbers.

Rules of this script: a value that was not measured is written n/a (never filled in); the scoring protocol and the seeds are those of killer_demo.py (voxel 0.5 m, tau 1 m, radar subsample seed 0, deterministic verification).

usage: PYTHONPATH=. python experiments/phase7/analyze_results.py [--out outputs/phase7]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# pair -> (kind, sessions); variants -> output directory of killer_demo.py runs.  Paths are relative to the repo root.
PAIRS = {
    "library day/night": dict(fn="killer_demo_library__library_night.json", seq="library", dirs={
        "Phase 6 rule, world field": "outputs/phase65_gyrobias", "consensus rule, world field": "outputs/phase65_gyrobias_cons", "vote, world field": "outputs/phase65_persession/library_dn", "vote, local field": "outputs/phase65_persession_local/library_dn"}),
    "canteen day/night": dict(fn="killer_demo_canteen__canteen_night.json", seq="canteen", dirs={
        "Phase 6 rule, world field": "outputs/phase65_gyrobias", "consensus rule, world field": "outputs/phase65_gyrobias_cons", "vote, world field": "outputs/phase65_persession/canteen_dn", "vote, local field": "outputs/phase65_persession_local/canteen_dn"}),
    "FOV library": dict(fn="killer_demo_library_A__library_B.json", seq="library", dirs={
        "Phase 6 rule, world field": "outputs/phase65_fov/library_phase6", "consensus rule, world field": "outputs/phase65_fov/library_consensus", "vote, world field": "outputs/phase65_persession/fov_library", "vote, local field": "outputs/phase65_persession_local/fov_library"}),
    "FOV canteen": dict(fn="killer_demo_canteen_A__canteen_B.json", seq="canteen", dirs={
        "Phase 6 rule, world field": "outputs/phase65_fov/canteen_phase6", "consensus rule, world field": "outputs/phase65_fov/canteen_consensus", "vote, world field": "outputs/phase65_persession/fov_canteen", "vote, local field": "outputs/phase65_persession_local/fov_canteen"}),
}
VARIANTS = ["Phase 6 rule, world field", "consensus rule, world field", "vote, world field", "vote, local field"]
NA = "n/a"


def load(pair: str, variant: str):
    p = REPO / PAIRS[pair]["dirs"][variant] / PAIRS[pair]["fn"]
    return json.loads(p.read_text()) if p.exists() else None


def _scores(d: dict, region: str = "union", tau: str = "tau1.0") -> dict:
    """label -> F-score of one result: A/B = the two sessions alone, naive, placement, fused, oracle"""
    out = {}
    singles = []
    for k, v in d["fscore"][region].items():
        f = v[tau]["fscore"]
        if k.endswith(" alone"):
            singles.append(f)
        else:
            out[k.split(":")[0].split(" (")[0]] = f
    out["A"], out["B"] = (singles + [None, None])[:2]
    return out


def table_odometry() -> list[dict]:
    spec = importlib.util.spec_from_file_location("rio", REPO / "experiments/phase65/radar_inertial_odometry.py")
    rio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rio)
    rows = []
    for seq in ("canteen", "canteen_night", "library", "library_night"):
        row = {"sequence": seq}
        for att, fname in (("IMU heading, free velocity", "ahrs_free"), ("IMU heading + velocity prior", "ahrs_vel"), ("heading fix, free velocity", "gyrobias_free"), ("heading fix + velocity prior", "gyrobias_vel"), ("heading fix + velocity prior + mount pitch", "gyrobias")):
            f = REPO / f"outputs/phase65/rio_{seq}_{fname}.npz"
            if not f.exists():
                row[f"{att} horizontal ATE m"] = row[f"{att} 3-D ATE m"] = NA
                continue
            z = np.load(f)
            ref = rio.reference_at(REPO, seq, z["t"])
            ok = np.isfinite(ref[:, 0, 0])
            p, q = z["T"][ok, :3, 3], ref[ok, :3, 3]
            row["path m"] = round(float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()), 1)
            row[f"{att} horizontal ATE m"] = round(_ate(p[:, :2], q[:, :2]), 2)
            row[f"{att} 3-D ATE m"] = round(_ate(p, q), 2)
        rows.append(row)
    return rows


def _ate(est: np.ndarray, ref: np.ndarray) -> float:
    """rms position error after the best rigid alignment (Umeyama, no scale)"""
    ce, cr = est.mean(0), ref.mean(0)
    U, _, Vt = np.linalg.svd((est - ce).T @ (ref - cr))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    d = est @ R.T + (cr - R @ ce) - ref
    return float(np.sqrt((d**2).sum(1).mean()))


def table_association() -> list[dict]:
    rows = []
    for pair in PAIRS:
        for v in VARIANTS:
            d = load(pair, v)
            if d is None:
                rows.append({"pair": pair, "variant": v, "edges / hypotheses": NA, "supporting": NA, "fused": NA})
                continue
            i = d["info"]
            sup = (i.get("placement_support_edges") or {}).get("1", NA)
            rows.append({"pair": pair, "variant": v, "edges / hypotheses": i["accepted_edges"], "supporting": sup, "fused": "yes" if "verdict" not in i else "no: " + i["verdict"].split(":")[0]})
    return rows


def table_fusion() -> list[dict]:
    rows = []
    for pair in PAIRS:
        for v in VARIANTS:
            d = load(pair, v)
            row = {"pair": pair, "variant": v}
            if d is None or "verdict" in d["info"]:
                row.update({"union F placement": NA, "union F fused": NA, "per-session F placement": NA, "per-session F fused": NA, "ATE placement": NA, "ATE fused": NA})
                rows.append(row)
                continue
            s = _scores(d)
            row["union F placement"], row["union F fused"] = s["placement"], s["fused"]
            ps = d.get("fscore_per_session")
            if ps:
                names = list(ps["placement"])
                row["per-session F placement"] = round(sum(ps["placement"][n]["fscore"] for n in names) / len(names), 3)
                row["per-session F fused"] = round(sum(ps["fused"][n]["fscore"] for n in names) / len(names), 3)
            else:
                row["per-session F placement"] = row["per-session F fused"] = NA          # not measured by that run: left empty on purpose
            pl = [x for k, x in d["ate_m"].items() if k.startswith("placement")]
            fu = [x for k, x in d["ate_m"].items() if k.startswith("fused")]
            row["ATE placement"], row["ATE fused"] = (list(pl[0].values()) if pl else NA), (list(fu[0].values()) if fu else NA)
            rows.append(row)
    return rows


def table_baselines(variant: str = "final pipeline") -> list[dict]:
    rows = []
    for pair in PAIRS:
        d = load(pair, variant)
        if d is None or "verdict" in d["info"]:
            continue
        for region in ("union", "overlap"):
            s = _scores(d, region)
            best = max(s["A"], s["B"])
            rows.append({"pair": pair, "region": region, "session A alone": s["A"], "session B alone": s["B"], "naive concatenation": s.get("naive concatenation", NA), "rigid placement": s["placement"], "fused": s["fused"], "oracle (reference poses)": s["oracle"],
                         "fused / best single": round(s["fused"] / best, 2), "placement / best single": round(s["placement"] / best, 2), "oracle / best single": round(s["oracle"] / best, 2),
                         "1.3x check (fused / best single >= 1.3)": "met" if s["fused"] / best >= 1.3 else "NOT met"})
    return rows


ABLATION_DIRS = {                                   # the final pipeline = velocity prior + mounting pitch + vote association + local drift field (outputs/phase7/final); each row removes ONE thing
    "full pipeline": lambda pair: f"outputs/phase7/final/{TAGS[pair]}",
    "- fusion step (rigid placement only)": lambda pair: f"outputs/phase7/final/{TAGS[pair]}",
    "- mounting pitch": lambda pair: f"outputs/phase7/velprior/{TAGS[pair]}",
    "- velocity prior (and mounting pitch)": lambda pair: PAIRS[pair]["dirs"]["vote, local field"],
    "- local field (Phase 6 world field)": lambda pair: f"outputs/phase7/ablation2/world_{TAGS[pair]}",
    "- tight vote tolerance (30 m / 15 deg)": lambda pair: f"outputs/phase7/ablation2/tol30_{TAGS[pair]}",
    "- vote association (Phase 6 acceptance rule)": lambda pair: f"outputs/phase7/ablation2/no_vote_{TAGS[pair]}",
    "- heading fix (IMU heading, velocity prior, no pitch; day/night pairs)": lambda pair: f"outputs/phase7/ablation2/ahrs_{TAGS[pair]}",
}
TAGS = {"library day/night": "library_dn", "canteen day/night": "canteen_dn", "FOV library": "fov_library", "FOV canteen": "fov_canteen"}
FINAL = "final pipeline"                                                                       # velocity prior + mounting pitch + vote association + local drift field (outputs/phase7/final): the headline variant of T3 / T4 and the figure
for _pair, _d in PAIRS.items():
    _d["dirs"][FINAL] = f"outputs/phase7/final/{TAGS[_pair]}"
VARIANTS = VARIANTS + [FINAL]


def _per_session_mean(d: dict, which: str):
    ps = d.get("fscore_per_session") if d else None
    if not ps or which not in ps:
        return None
    return sum(v["fscore"] for v in ps[which].values()) / len(ps[which])


def table_ablation() -> list[dict]:
    rows = []
    for pair in PAIRS:
        full = None
        for comp, dirf in ABLATION_DIRS.items():
            p = REPO / dirf(pair) / PAIRS[pair]["fn"]
            d = json.loads(p.read_text()) if p.exists() else None
            which = "placement" if comp.startswith("- fusion") else "fused"
            val = _per_session_mean(d, which)
            if comp == "full pipeline":
                full = val
            i = d["info"] if d else {}
            fused = "n/a (not run)" if d is None else ("yes" if "verdict" not in i else "NOT fused")
            rows.append({"pair": pair, "variant": comp, "fused": fused, "supporting queries / edges": (i.get("placement_support_edges") or {}).get("1", NA) if d else NA,
                         "per-session mean F (final map)": round(val, 3) if val is not None else NA,
                         "change vs full pipeline": round(val - full, 3) if (val is not None and full is not None) else NA})
    return rows


def table_bandwidth() -> list[dict]:
    p = REPO / "outputs/phase7/bytes_super4dr.json"
    if not p.exists():
        return []
    rows = []
    for pair, rep in json.loads(p.read_text()).items():
        for sid, v in rep["sessions"].items():
            rows.append({"pair": pair, "session": sid, "keyframes": v["keyframes"], "duration s": v["duration_s"], "bytes / keyframe broadcast": v["bytes_per_keyframe_broadcast"],
                         "online KB/s median": v["online_KB_per_s"]["median"], "online KB/s p95": v["online_KB_per_s"]["p95"], "online KB/s max": v["online_KB_per_s"]["max"], "edge messages": v["edge_messages"],
                         "total avg KB/s incl. ADMM consolidation (Phase 6 solver)": v["total_avg_KB_per_s"], "budget (median <= 10 KB/s)": "met" if v["online_KB_per_s"]["median"] <= 10 else "NOT met"})
    return rows


def table_headroom() -> list[dict]:
    p = REPO / "outputs/phase7/headroom.json"
    if not p.exists():
        return []
    rows = []
    for pair, variants in json.loads(p.read_text()).items():
        sessions = list(variants["placement"])
        for s in sessions:
            row = {"pair": pair, "session": s}
            for v, d in variants.items():
                row["perfect edges (pipeline pairs)" if v.startswith("perfect edges, same") else "perfect edges (dense pairs)" if v.startswith("perfect edges, dense") else v] = d[s]["union"]
            orc, pl = variants["oracle (reference poses)"][s]["union"], variants["placement"][s]["union"]
            best_perfect = max(d[s]["union"] for v, d in variants.items() if v.startswith("perfect"))
            row["headroom (oracle - placement)"] = round(orc - pl, 3)
            row["share of the headroom the best perfect edges close"] = f"{100 * (best_perfect - pl) / (orc - pl):.0f}%" if orc - pl > 0.005 else NA
            rows.append(row)
    return rows


SELECTION = REPO / "outputs/phase7/heading_selection/results"
HEADING_SEQS = ["canteen", "canteen_night", "library", "library_night", "building1", "building2", "gym", "parking1", "parking2", "straight", "ntu_cp", "ntu_garden", "ntu_nyl", "ntu_loop1", "ntu_loop2", "ntu_loop3"]


def _ci(v: dict, key: str = "ate_m") -> str:
    lo, hi = v["F_ci95" if key == "F" else "ci95"]
    nd = 3 if key == "F" else 2
    return f"{v[key]:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def table_heading_ate() -> list[dict]:
    """T8: horizontal ATE (m) of four odometry versions with 95 % block-bootstrap intervals (experiments/phase7/heading_selection/scripts/bootstrap_ate.py) and the paired verdicts; n/a where a version was not run"""
    f = SELECTION / "bootstrap_ate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    rows = []
    for seq in HEADING_SEQS:
        r = res.get(seq)
        row = {"sequence": seq}
        for lab, name in (("original", "IMU heading, free velocity"), ("ekf", "standard Doppler+IMU EKF"), ("always", "bias always applied"), ("now", "held-out selection (final)")):
            v = r["versions"].get(lab) if r else None
            row[f"{name} horizontal ATE m [95%]"] = _ci(v["h"]) if v else NA
        for pair in ("now - original", "now - ekf", "now - always"):
            v = r["pairs"].get(pair) if r else None
            row[f"final vs {pair.split(' - ')[1]}"] = f"{v['h']['diff_m']:+.2f} ({v['h']['verdict']})" if v else NA
        rows.append(row)
    return rows


def table_heading_mapf() -> list[dict]:
    """T9: local-map F-score at 1 m (mean over 100 frames of the run, +-60 s maps) with 95 % block-bootstrap intervals (bootstrap_mapf.py), the paired verdicts, the chance precision of the final version"""
    rows = []
    for seq in HEADING_SEQS:
        f = SELECTION / f"bootstrap_mapf_{seq}.json"
        r = json.loads(f.read_text()).get(seq) if f.exists() else None
        row = {"sequence": seq, "frames scored": r["frames_scored"] if r else NA}
        for lab, name in (("original", "IMU heading, free velocity"), ("always", "bias always applied"), ("now", "held-out selection (final)")):
            v = r["versions"].get(lab) if r else None
            row[f"{name} F [95%]"] = _ci(v, "F") if v else NA
            if lab == "now":
                row["chance precision (final)"] = v["chance_precision"] if v else NA
        for pair in ("now - original", "now - always"):
            v = r["pairs"].get(pair) if r else None
            row[f"final vs {pair.split(' - ')[1]}"] = f"{v['diff_F']:+.3f} ({v['verdict']})" if v else NA
        rows.append(row)
    return rows


def table_heading_choice() -> list[dict]:
    """T10: what the held-out selection chose per sequence, from the record the odometry script saves next to the trajectory (rio_<seq>_gyrobias.json); n/a where that record does not exist"""
    rows = []
    for seq in HEADING_SEQS:
        f = REPO / f"outputs/phase65/rio_{seq}_gyrobias.json"
        r = json.loads(f.read_text()) if f.exists() else None
        cv = r.get("cv") if r else None
        rows.append({"sequence": seq, "heading chosen": r["heading"] if r else NA,
                     "gyro-z bias deg/s per segment": r["gyro_z_bias_deg_s"] if r else NA,
                     "held-out score K=1..4 (IMU heading = 1)": " ".join(f"{cv['scores'][k]:.3f}" for k in sorted(cv["scores"], key=int)) if cv else NA,
                     "standard error of the best": cv["se_of_best"] if cv else NA,
                     "mounting pitch deg": r.get("mount_pitch_deg", NA) if r else NA})
    return rows



def reproducibility_check() -> list[str]:
    """two independent runs of the same configuration (vote, world field) must give the same numbers"""
    msgs = []
    pairs = {"library day/night": "library_dn", "canteen day/night": "canteen_dn", "FOV library": "fov_library", "FOV canteen": "fov_canteen"}
    for pair, tag in pairs.items():
        a = REPO / "outputs/phase65_multihyp2" / tag / PAIRS[pair]["fn"]
        b = REPO / PAIRS[pair]["dirs"]["vote, world field"] / PAIRS[pair]["fn"]
        if not (a.exists() and b.exists()):
            msgs.append(f"{pair}: n/a (a run is missing)")
            continue
        ja, jb = json.loads(a.read_text()), json.loads(b.read_text())
        same = ja["fscore"] == jb["fscore"] and ja["ate_m"] == jb["ate_m"] and ja["info"].get("accepted_edges") == jb["info"].get("accepted_edges") and ja["info"].get("placement_support_edges") == jb["info"].get("placement_support_edges")
        msgs.append(f"{pair}: {'identical' if same else 'DIFFERENT'}")
    return msgs


def write_table(out: Path, name: str, rows: list[dict]) -> str:
    if not rows:
        return ""
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join("| " + " | ".join(str(r.get(c, NA)) for c in cols) + " |" for r in rows)
    (out / f"{name}.md").write_text(md + "\n")
    return md


def figure_per_session(out: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 5.5))
    x, w = 0.0, 0.38
    ticks, labels, first = [], [], True
    for pair in PAIRS:
        d = load(pair, FINAL)
        if d is None or not d.get("fscore_per_session"):
            continue
        ps = d["fscore_per_session"]
        for s in ps["placement"]:
            p, f = ps["placement"][s]["fscore"], ps["fused"][s]["fscore"]
            ax.bar(x - w / 2, p, w, color="0.65", label="rigid placement" if first else None)
            ax.bar(x + w / 2, f, w, color="tab:green", label="fused (drift field, local)" if first else None)
            ax.text(x, max(p, f) + 0.012, f"{f - p:+.3f}", ha="center", fontsize=9, color="tab:green" if f - p >= -0.0005 else "tab:red")
            ticks.append(x)
            labels.append(f"{pair}\n{s}")
            first = False
            x += 1
        x += 0.6
    if not ticks:
        plt.close(fig)
        return None
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7, rotation=25)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("F-score at 1 m, each session's own map vs the LiDAR reference")
    ax.set_title("Per-session map accuracy: rigid placement vs fused (numbers = fused - placement)")
    ax.legend(loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out / "fig_per_session_fscore.png"
    fig.savefig(path, dpi=100)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "outputs/phase7")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tables = {"T1_odometry": table_odometry(), "T2_association": table_association(), "T3_fusion": table_fusion(), "T4_baselines": table_baselines(), "T5_ablation": table_ablation(), "T6_bandwidth": table_bandwidth(), "T7_headroom": table_headroom(), "T8_heading_ate": table_heading_ate(), "T9_heading_mapf": table_heading_mapf(), "T10_heading_choice": table_heading_choice()}
    for name, rows in tables.items():
        print(f"\n## {name}\n{write_table(a.out, name, rows)}")
    (a.out / "results.json").write_text(json.dumps(tables, indent=1, default=str))
    fig = figure_per_session(a.out)
    print("\nfigure:", fig)
    msgs = reproducibility_check()
    print("\nreproducibility (two independent runs, same configuration):", *msgs, sep="\n  ")
    (a.out / "reproducibility.txt").write_text("\n".join(msgs) + "\n")


if __name__ == "__main__":
    main()
