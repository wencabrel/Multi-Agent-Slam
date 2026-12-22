from __future__ import annotations

import json
from pathlib import Path

from adaptive_backend import fold_of
from run_factorial import NAMES, REFERENCE_UNION_ATE, load_problem, own_ate, union_ate
from variance_physical import estimate, public_record

WORK = Path(__file__).resolve().parent


def main() -> None:
    _, placed, references, times, _, edges = load_problem()
    train = [edge for edge in edges if fold_of(edge) != 2]
    validation = [edge for edge in edges if fold_of(edge) == 2]
    validation_records = estimate(placed, times, train, validation_edges=validation)
    selected = min(validation_records, key=lambda row: row["validation_trimmed_mean_sigma_r2"])
    iteration = selected["iteration"]
    full_records = estimate(placed, times, edges, max_iterations=iteration)
    final = full_records[-1]
    corrected = final["corrected"]
    ate = union_ate(corrected, references)
    result = {
        "method": "leverage-corrected physical variance components with route-blocked held-out early stopping",
        "validation_fold": 2,
        "validation_edges": len(validation),
        "training_edges": len(train),
        "validation_history": [public_record(record) for record in validation_records],
        "selected_iteration": iteration,
        "selection_uses_ground_truth": False,
        "full_fit_history": [public_record(record) for record in full_records],
        "converged": bool(final["solver_success"]),
        "union_ate_m": ate,
        "per_session_ate_m": {
            name: own_ate(corrected[i][:, :2], references[i]) for i, name in enumerate(NAMES)
        },
        "incumbent_ate_m": REFERENCE_UNION_ATE,
        "beats_incumbent": bool(ate < REFERENCE_UNION_ATE),
        "tuning_status": "early stopping selected on tuned SNAIL development edges",
    }
    (WORK / "variance_earlystop_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
