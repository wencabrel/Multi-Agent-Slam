from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np

from backend import optimise_generic, optimise_physical
from core.consensus.placement import place_sessions
from core.consensus.riemannian_admm import Edge, _scaled
from core.consensus.trajectory_pgo import relative, wrap

WORK = Path(__file__).resolve().parent
DATA = WORK / "inputs/snail"
NAMES = ("R", "S", "D")
ODO_SIGMA = (0.141, np.radians(0.578))
INTER_SIGMA = (1.39, np.radians(0.91))
KNOT_SPACING = 50
STATES = ("world_field", "local_field", "physical_field")
PRIORS = (False, True)
AUDITS = (False, True)
LOSSES = ("quadratic", "huber", "gnc")
REFERENCE_UNION_ATE = 15.62
PREVIOUS_DRIFT_FIELD_ATE = 21.15


def rigid2(source, target):
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_mean).T @ (target - target_mean))
    correction = np.eye(2)
    correction[1, 1] = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ correction @ u.T
    return rotation, target_mean - rotation @ source_mean


def own_ate(source, target):
    rotation, translation = rigid2(source, target)
    error = source @ rotation.T + translation - target
    return float(np.sqrt(np.mean(np.sum(error**2, axis=1))))


def union_ate(poses, references):
    source = np.concatenate([p[:, :2] for p in poses])
    target = np.concatenate(references)
    rotation, translation = rigid2(source, target)
    aligned = source @ rotation.T + translation
    error = aligned - target
    return float(np.sqrt(np.mean(np.sum(error**2, axis=1))))


def load_problem():
    sessions = {name: dict(np.load(DATA / f"snail_{name}.npz")) for name in NAMES}
    poses = []
    references = []
    times = []
    for name in NAMES:
        session = sessions[name]
        poses.append(
            np.column_stack(
                [
                    session["p"][:, 0],
                    session["p"][:, 1],
                    np.arctan2(session["R"][:, 1, 0], session["R"][:, 0, 0]),
                ]
            )
        )
        references.append(session["ref_xy"])
        times.append(session["t"])
    edges = []
    for ia, a in enumerate(NAMES):
        for ib, b in enumerate(NAMES):
            z = np.load(DATA / f"constraints_128_{a}__{b}.npz")
            accepted = (z["contrast"] >= 3) & (z["agree"] >= 4)
            edges.extend(
                (ib, int(k), ia, int(q), measurement)
                for q, k, measurement in zip(z["q"][accepted], z["k"][accepted], z["z"][accepted])
            )
    placed = place_sessions(poses, edges)
    inter = [Edge(e[0], e[1], e[2], e[3], e[4], *INTER_SIGMA) for e in edges]
    odometry = [
        [
            (k, k + 1, relative(p[k], p[k + 1]), *ODO_SIGMA)
            for k in range(len(p) - 1)
        ]
        for p in poses
    ]
    return poses, placed, references, times, odometry, inter


def solve_generic(placed, odometry, inter, state, prior, audit, loss, method="trf", polish=True):
    started = time.time()
    kept_edges = inter
    audit_kept = len(inter)
    kwargs = {
        "local_field": state == "local_field",
        "field_prior": (10.0, np.radians(1.0)) if prior else None,
    }
    if audit:
        _, keep, _ = optimise_generic(
            placed,
            odometry,
            inter,
            KNOT_SPACING,
            loss="gnc",
            return_weights=True,
            **kwargs,
        )
        audit_kept = int(keep.sum())
        kept_edges = [edge for edge, retained in zip(inter, keep) if retained]
    corrected, info = optimise_generic(
        placed,
        odometry,
        kept_edges,
        KNOT_SPACING,
        loss=loss,
        method=method,
        polish=polish,
        **kwargs,
    )
    info["elapsed_s"] = time.time() - started
    info["audit_kept"] = audit_kept
    return corrected, kept_edges, info


def solve_physical(placed, times, inter, prior, audit, loss):
    started = time.time()
    kept_edges = inter
    audit_kept = len(inter)
    if audit:
        _, keep, _ = optimise_physical(
            placed,
            inter,
            KNOT_SPACING,
            times,
            physical_prior=prior,
            loss="gnc",
            return_weights=True,
        )
        audit_kept = int(keep.sum())
        kept_edges = [edge for edge, retained in zip(inter, keep) if retained]
    corrected, info = optimise_physical(
        placed,
        kept_edges,
        KNOT_SPACING,
        times,
        physical_prior=prior,
        loss=loss,
    )
    info["elapsed_s"] = time.time() - started
    info["audit_kept"] = audit_kept
    return corrected, kept_edges, info


def residual_metrics(poses, edges):
    residuals = np.array(
        [
            _scaled(
                relative(poses[e.pa][e.ia], poses[e.pb][e.ib]) - e.z,
                e.st,
                e.sr,
            )
            for e in edges
        ]
    )
    norms = np.linalg.norm(residuals, axis=1)
    translation = np.array(
        [
            relative(poses[e.pa][e.ia], poses[e.pb][e.ib])[:2] - e.z[:2]
            for e in edges
        ]
    )
    translation_norm = np.linalg.norm(translation, axis=1)
    rotation = np.array(
        [
            wrap(relative(poses[e.pa][e.ia], poses[e.pb][e.ib])[2] - e.z[2])
            for e in edges
        ]
    )
    return {
        "sigma_residual_median": float(np.median(norms)),
        "sigma_residual_p95": float(np.percentile(norms, 95)),
        "translation_residual_median_m": float(np.median(translation_norm)),
        "translation_residual_p95_m": float(np.percentile(translation_norm, 95)),
        "rotation_residual_median_deg": float(np.degrees(np.median(np.abs(rotation)))),
        "rotation_residual_p95_deg": float(np.degrees(np.percentile(np.abs(rotation), 95))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--one", action="store_true")
    args = parser.parse_args()
    original, placed, references, times, odometry, inter = load_problem()
    output = WORK / "factorial_results.jsonl"
    completed = set()
    if args.resume and output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            completed.add((row["state"], row["physical_prior"], row["residual_audit"], row["loss"]))
    baseline = {
        "dataset": "SNAIL R/S/D",
        "tuning_status": "tuned development set",
        "edges": len(inter),
        "odometry_union_ate_m": union_ate(original, references),
        "placement_union_ate_m": union_ate(placed, references),
        "placement_per_session_ate_m": {
            name: own_ate(placed[i][:, :2], references[i]) for i, name in enumerate(NAMES)
        },
        "published_central_backend_union_ate_m": REFERENCE_UNION_ATE,
        "previous_drift_field_union_ate_m": PREVIOUS_DRIFT_FIELD_ATE,
    }
    (WORK / "factorial_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
    combinations = list(itertools.product(STATES, PRIORS, AUDITS, LOSSES))
    for state, prior, audit, loss in combinations:
        key = (state, prior, audit, loss)
        if key in completed:
            continue
        print(f"RUN {key}", flush=True)
        try:
            if state == "physical_field":
                corrected, kept, info = solve_physical(placed, times, inter, prior, audit, loss)
            else:
                corrected, kept, info = solve_generic(
                    placed, odometry, inter, state, prior, audit, loss
                )
            ate = union_ate(corrected, references)
            row = {
                "dataset": "SNAIL R/S/D",
                "tuning_status": "tuned development set",
                "state": state,
                "physical_prior": prior,
                "residual_audit": audit,
                "loss": loss,
                "union_ate_m": ate,
                "per_session_ate_m": {
                    name: own_ate(corrected[i][:, :2], references[i])
                    for i, name in enumerate(NAMES)
                },
                "beats_existing_15_62m": bool(ate < REFERENCE_UNION_ATE),
                "converged": bool(
                    info["success"]
                    and info["optimality"] is not None
                    and info["relative_optimality"] <= 1e-4
                    and np.isfinite(ate)
                ),
                **info,
                **residual_metrics(corrected, kept),
            }
        except Exception as error:
            row = {
                "dataset": "SNAIL R/S/D",
                "tuning_status": "tuned development set",
                "state": state,
                "physical_prior": prior,
                "residual_audit": audit,
                "loss": loss,
                "converged": False,
                "error": f"{type(error).__name__}: {error}",
            }
        with output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if args.one:
            break
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    with (WORK / "factorial_results.csv").open("w", newline="") as stream:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    converged = [row for row in rows if row.get("converged")]
    summary = {
        "cells_total": len(combinations),
        "cells_run": len(rows),
        "cells_converged": len(converged),
        "all_cells_converged": len(converged) == len(combinations),
        "best": min(converged, key=lambda row: row["union_ate_m"]) if converged else None,
        "existing_union_ate_m": REFERENCE_UNION_ATE,
    }
    (WORK / "factorial_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
