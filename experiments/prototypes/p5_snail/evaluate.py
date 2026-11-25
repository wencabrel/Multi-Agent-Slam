"""Stage 3 of the SNAIL Phase 5 prototype: score retrieval with reference positions.

Design: docs/design/p5_snail_prototype.md (ADR 0010). The only stage besides build_submaps.py
that reads keyframes_gt.npz, and only to score. Results are "oracle odometry (upper bound)".

usage: python -I experiments/prototypes/p5_snail/evaluate.py --repo .
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def recall_at_k(topk: np.ndarray, q_xy: np.ndarray, d_xy: np.ndarray, radius: float, ks):
    """Recall@k over queries that have at least one database keyframe within `radius`."""
    dd = np.linalg.norm(q_xy[:, None] - d_xy[None], axis=-1)
    has_pos = (dd <= radius).any(1)
    hit = {
        k: np.array([(dd[i, topk[i, :k]] <= radius).any() for i in range(len(q_xy))]) for k in ks
    }
    return {f"R@{k}": float(hit[k][has_pos].mean()) for k in ks}, int(has_pos.sum()), hit, dd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("experiments/configs/p5_snail.yaml"))
    a = ap.parse_args()
    repo = a.repo.resolve()
    cfg = yaml.safe_load((repo / a.config).read_text())
    out = repo / cfg["out_dir"]
    ev = cfg["evaluation"]
    S = cfg["descriptor"]["sectors"]
    gt = {r: np.load(out / r / "keyframes_gt.npz") for r in cfg["sessions"]}
    report = dict(label="oracle odometry (upper bound)", positive_radius_m=ev["positive_radius_m"])
    for qr, dr in ev["pairs"]:
        z = np.load(out / f"retrieval_{qr}_to_{dr}.npz")
        q_xy, d_xy = gt[qr]["xy"], gt[dr]["xy"]
        entry = {}
        for name in ("G", "GP"):
            rec, n_pos, hit, dd = recall_at_k(
                z[f"{name}_topk"], q_xy, d_xy, ev["positive_radius_m"], ev["recall_k"]
            )
            # true relative heading of the top-1 pair vs the descriptor's best yaw shift
            top1 = z[f"{name}_topk"][:, 0]
            dyaw = np.degrees(np.angle(np.exp(1j * (gt[dr]["yaw"][top1] - gt[qr]["yaw"]))))
            ok = hit[1] & (dd <= ev["positive_radius_m"]).any(1)
            shift_deg = z[f"{name}_shift"][np.arange(len(top1)), top1] * 360.0 / S
            entry[name] = dict(
                **rec,
                queries_with_positive=n_pos,
                median_abs_true_heading_diff_deg_correct_top1=(
                    float(np.median(np.abs(dyaw[ok]))) if ok.any() else None
                ),
                median_best_shift_deg_correct_top1=(
                    float(np.median(shift_deg[ok])) if ok.any() else None
                ),
            )
        report[f"{qr}->{dr}"] = entry
        print(f"{qr}->{dr}: " + json.dumps(entry), flush=True)
    (out / "evaluation.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
