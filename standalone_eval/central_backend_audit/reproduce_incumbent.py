from __future__ import annotations

import json
from pathlib import Path

from run_factorial import (
    NAMES,
    REFERENCE_UNION_ATE,
    load_problem,
    own_ate,
    residual_metrics,
    solve_physical,
    union_ate,
)

WORK = Path(__file__).resolve().parent


def main() -> None:
    _, placed, references, times, _, inter = load_problem()
    corrected, kept, info = solve_physical(
        placed, times, inter, prior=True, audit=False, loss="gnc"
    )
    ate = union_ate(corrected, references)
    result = {
        "edges": len(inter),
        "expected_edges": 298,
        "placement_union_ate_m": union_ate(placed, references),
        "expected_placement_union_ate_m": 39.51,
        "incumbent_union_ate_m": ate,
        "published_incumbent_union_ate_m": REFERENCE_UNION_ATE,
        "absolute_reproduction_error_m": abs(ate - REFERENCE_UNION_ATE),
        "per_session_ate_m": {
            name: own_ate(corrected[i][:, :2], references[i]) for i, name in enumerate(NAMES)
        },
        "converged": bool(info["success"] and info["relative_optimality"] <= 1e-4),
        **info,
        **residual_metrics(corrected, kept),
    }
    (WORK / "incumbent_reproduction.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if len(inter) != 298:
        raise SystemExit("edge reproduction gate failed")
    if abs(result["placement_union_ate_m"] - 39.51) > 0.05:
        raise SystemExit("placement reproduction gate failed")
    if not result["converged"]:
        raise SystemExit("incumbent convergence gate failed")
    if abs(ate - REFERENCE_UNION_ATE) > 0.15:
        raise SystemExit("incumbent metric reproduction gate failed")


if __name__ == "__main__":
    main()
