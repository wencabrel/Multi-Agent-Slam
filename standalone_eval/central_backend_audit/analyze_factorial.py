from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
FACTORS = ("state", "physical_prior", "residual_audit", "loss")
EXPECTED_CELLS = 36
EXISTING_ATE = 15.62


def main() -> None:
    source = WORK / "factorial_results_repaired.jsonl"
    if not source.exists():
        source = WORK / "factorial_results.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    keys = [
        (row["state"], row["physical_prior"], row["residual_audit"], row["loss"]) for row in rows
    ]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate factorial cells")
    converged = [row for row in rows if row.get("converged")]
    effects = {}
    for factor in FACTORS:
        levels = sorted({row[factor] for row in converged}, key=str)
        effects[factor] = {}
        for level in levels:
            selected = [row for row in converged if row[factor] == level]
            effects[factor][str(level)] = {
                "n": len(selected),
                "mean_union_ate_m": float(np.mean([row["union_ate_m"] for row in selected])),
                "median_union_ate_m": float(np.median([row["union_ate_m"] for row in selected])),
                "mean_solver_seconds": float(np.mean([row["elapsed_s"] for row in selected])),
            }
    interactions = {}
    for first, second in (("state", "loss"), ("physical_prior", "residual_audit")):
        interactions[f"{first}__{second}"] = {}
        for a in sorted({row[first] for row in converged}, key=str):
            for b in sorted({row[second] for row in converged}, key=str):
                selected = [row for row in converged if row[first] == a and row[second] == b]
                if selected:
                    interactions[f"{first}__{second}"][f"{a}|{b}"] = {
                        "n": len(selected),
                        "mean_union_ate_m": float(
                            np.mean([row["union_ate_m"] for row in selected])
                        ),
                    }
    best = min(converged, key=lambda row: row["union_ate_m"]) if converged else None
    result = {
        "cells_expected": EXPECTED_CELLS,
        "cells_run": len(rows),
        "cells_converged": len(converged),
        "all_cells_run": len(rows) == EXPECTED_CELLS,
        "all_cells_converged": len(converged) == EXPECTED_CELLS,
        "nonconverged_cells": [row for row in rows if not row.get("converged")],
        "main_effects": effects,
        "interactions": interactions,
        "best_converged_cell": best,
        "existing_union_ate_m": EXISTING_ATE,
        "beats_existing": bool(best and best["union_ate_m"] < EXISTING_ATE),
        "selection_status": "tuned on SNAIL R/S/D; frozen evaluation is a separate stage",
    }
    (WORK / "factorial_effects.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if len(rows) != EXPECTED_CELLS:
        raise SystemExit("factorial incomplete")
    if len(converged) != EXPECTED_CELLS:
        raise SystemExit("convergence gate failed")
    if not result["beats_existing"]:
        raise SystemExit("existing-backend improvement gate failed")


if __name__ == "__main__":
    main()
