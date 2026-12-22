from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.consensus.riemannian_admm import Edge
from run_factorial import load_problem, residual_metrics, solve_generic, solve_physical, union_ate

WORK = Path(__file__).resolve().parent


def corrupted_edges(edges, lengths, fraction, seed):
    rng = np.random.default_rng(seed)
    output = []
    for edge in edges:
        target = int(rng.integers(0, lengths[edge.pb])) if rng.random() < fraction else edge.ib
        output.append(Edge(edge.pa, edge.ia, edge.pb, target, edge.z, edge.st, edge.sr))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("physical", "physical_audit", "generic"))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--seeds", type=int, default=6)
    args = parser.parse_args()
    if args.summarize:
        rows = [
            json.loads(line) for line in (WORK / "robustness_trials.jsonl").read_text().splitlines()
        ]
        summary = {}
        for config in ("physical", "physical_audit", "generic"):
            for fraction in (0.0, 0.2, 0.4):
                selected = [
                    row
                    for row in rows
                    if row["config"] == config and row["wrong_fraction"] == fraction
                ]
                values = np.array([row["union_ate_m"] for row in selected])
                summary[f"{config}|{fraction}"] = {
                    "trials": len(selected),
                    "all_converged": all(row["converged"] for row in selected),
                    "mean_ate_m": float(values.mean()),
                    "std_ate_m": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min_ate_m": float(values.min()),
                    "max_ate_m": float(values.max()),
                    "median_kept_edges": float(np.median([row["kept_edges"] for row in selected])),
                }
        (WORK / "robustness_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return
    if not args.config:
        raise ValueError("--config is required unless summarizing")
    _, placed, references, times, odometry, edges = load_problem()
    output = WORK / "robustness_trials.jsonl"
    completed = set()
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            completed.add((row["config"], row["wrong_fraction"], row["seed"]))
    trials = [(0.0, 0)] + [
        (fraction, seed) for fraction in (0.2, 0.4) for seed in range(args.seeds)
    ]
    for fraction, seed in trials:
        if (args.config, fraction, seed) in completed:
            continue
        modified = corrupted_edges(edges, [len(p) for p in placed], fraction, seed)
        print(f"ROBUSTNESS {args.config} wrong={fraction} seed={seed}", flush=True)
        if args.config in ("physical", "physical_audit"):
            corrected, kept, info = solve_physical(
                placed, times, modified, True, args.config == "physical_audit", "gnc"
            )
        else:
            corrected, kept, info = solve_generic(
                placed, odometry, modified, "world_field", True, False, "gnc"
            )
        row = {
            "config": args.config,
            "wrong_fraction": fraction,
            "seed": seed,
            "union_ate_m": union_ate(corrected, references),
            "converged": bool(info["success"]),
            "relative_optimality": info["relative_optimality"],
            "elapsed_s": info["elapsed_s"],
            "kept_edges": len(kept) if fraction == 0 else info["kept_edges"],
            **residual_metrics(corrected, kept),
        }
        with output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
