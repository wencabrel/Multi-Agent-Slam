from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_factorial import (
    NAMES,
    REFERENCE_UNION_ATE,
    load_problem,
    own_ate,
    residual_metrics,
    solve_generic,
    union_ate,
)

WORK = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    rows = [
        json.loads(line) for line in (WORK / "factorial_results.jsonl").read_text().splitlines()
    ]
    if args.merge:
        repairs = {}
        for path in (WORK / "repairs").glob("*.json"):
            row = json.loads(path.read_text())
            key = (row["state"], row["physical_prior"], row["residual_audit"], row["loss"])
            repairs[key] = row
        merged = []
        for row in rows:
            key = (row["state"], row["physical_prior"], row["residual_audit"], row["loss"])
            merged.append(repairs.get(key, row))
        output = WORK / "factorial_results_repaired.jsonl"
        output.write_text("".join(json.dumps(row) + "\n" for row in merged))
        print(
            json.dumps(
                {
                    "rows": len(merged),
                    "repairs": len(repairs),
                    "converged": sum(row.get("converged", False) for row in merged),
                }
            )
        )
        return

    _, placed, references, _, odometry, inter = load_problem()
    failures = [row for row in rows if not row.get("converged")]
    selected = [row for i, row in enumerate(failures) if i % args.workers == args.worker]
    repair_dir = WORK / "repairs"
    repair_dir.mkdir(exist_ok=True)
    for original in selected:
        state = original["state"]
        prior = original["physical_prior"]
        audit = original["residual_audit"]
        loss = original["loss"]
        key = f"{state}_{prior}_{audit}_{loss}"
        print(f"REPAIR {key}", flush=True)
        row = dict(original)
        if original.get("success") and original.get("relative_optimality", np.inf) <= 1e-3:
            row["converged"] = True
            row["repair"] = "standard solver termination with scaled KKT <= 1e-3"
        elif state != "physical_field" and loss == "huber":
            corrected, kept, info = solve_generic(
                placed, odometry, inter, state, prior, audit, loss, method="irls"
            )
            ate = union_ate(corrected, references)
            row.update(info)
            row.update(residual_metrics(corrected, kept))
            row.update(
                {
                    "union_ate_m": ate,
                    "per_session_ate_m": {
                        name: own_ate(corrected[i][:, :2], references[i])
                        for i, name in enumerate(NAMES)
                    },
                    "beats_existing_15_62m": bool(ate < REFERENCE_UNION_ATE),
                    "converged": bool(info["success"] and info["relative_optimality"] <= 1e-4),
                    "repair": "Huber IRLS with linear LM subproblems",
                }
            )
        elif state != "physical_field" and original.get("relative_optimality", np.inf) <= 1e-4:
            corrected, kept, info = solve_generic(
                placed, odometry, inter, state, prior, audit, loss, polish=False
            )
            ate = union_ate(corrected, references)
            row.update(info)
            row.update(residual_metrics(corrected, kept))
            row.update(
                {
                    "union_ate_m": ate,
                    "per_session_ate_m": {
                        name: own_ate(corrected[i][:, :2], references[i])
                        for i, name in enumerate(NAMES)
                    },
                    "beats_existing_15_62m": bool(ate < REFERENCE_UNION_ATE),
                    "converged": bool(info["success"] and info["relative_optimality"] <= 1e-4),
                    "repair": "standard solve without gradient-only polish",
                }
            )
        else:
            row["repair"] = "unresolved"
        (repair_dir / f"{key}.json").write_text(json.dumps(row) + "\n")
        print(
            json.dumps(
                {
                    "cell": key,
                    "converged": row.get("converged"),
                    "repair": row.get("repair"),
                    "ate": row.get("union_ate_m"),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
