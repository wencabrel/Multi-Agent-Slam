from __future__ import annotations

import itertools
import json
from pathlib import Path

from backend import optimise_physical
from run_factorial import NAMES, REFERENCE_UNION_ATE, load_problem, own_ate, union_ate

WORK = Path(__file__).resolve().parent


def main() -> None:
    _, placed, references, times, _, edges = load_problem()
    output = WORK / "physical_full_grid.jsonl"
    completed = set()
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            completed.add((row["spacing"], row["scale_rate"]))
    for spacing, scale_rate in itertools.product((25, 50, 100, 200), (0.01, 0.03, 0.1)):
        if (spacing, scale_rate) in completed:
            continue
        print(f"FULL spacing={spacing} scale_rate={scale_rate}", flush=True)
        corrected, info = optimise_physical(
            placed,
            edges,
            spacing,
            times,
            physical_prior=True,
            loss="gnc",
            rate_prior=1e-3,
            scale_prior=0.3,
            scale_rate_prior=scale_rate,
        )
        ate = union_ate(corrected, references)
        row = {
            "spacing": spacing,
            "scale_rate": scale_rate,
            "converged": bool(info["success"]),
            "union_ate_m": ate,
            "per_session_ate_m": {
                name: own_ate(corrected[i][:, :2], references[i]) for i, name in enumerate(NAMES)
            },
            "beats_incumbent": bool(ate < REFERENCE_UNION_ATE),
            "solver": info,
            "tuning_status": "full-data ATE comparison on tuned SNAIL development set",
        }
        with output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(
            json.dumps(
                {
                    "spacing": spacing,
                    "scale_rate": scale_rate,
                    "ate": ate,
                    "converged": row["converged"],
                }
            ),
            flush=True,
        )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    if len(rows) == 12:
        best = min((row for row in rows if row["converged"]), key=lambda row: row["union_ate_m"])
        summary = {
            "configurations": len(rows),
            "all_converged": all(row["converged"] for row in rows),
            "best": best,
            "incumbent_ate_m": REFERENCE_UNION_ATE,
            "beats_incumbent": bool(best["union_ate_m"] < REFERENCE_UNION_ATE),
        }
        (WORK / "physical_full_grid_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
