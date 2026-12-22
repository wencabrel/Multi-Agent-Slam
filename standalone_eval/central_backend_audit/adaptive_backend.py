from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from backend import optimise_physical
from core.consensus.riemannian_admm import _scaled
from core.consensus.trajectory_pgo import relative
from run_factorial import NAMES, REFERENCE_UNION_ATE, load_problem, own_ate, union_ate

WORK = Path(__file__).resolve().parent
SPACINGS = (25, 50, 100, 200)
SCALE_RATES = (0.01, 0.03, 0.1)
FOLDS = 3


def edge_score(poses, edges):
    values = []
    for edge in edges:
        residual = _scaled(
            relative(poses[edge.pa][edge.ia], poses[edge.pb][edge.ib]) - edge.z,
            edge.st,
            edge.sr,
        )
        values.append(np.sum(residual**2))
    values = np.asarray(values)
    return {
        "median_sigma_r2": float(np.median(values)),
        "p90_sigma_r2": float(np.percentile(values, 90)),
        "trimmed_mean_sigma_r2": float(np.mean(np.sort(values)[: max(1, int(0.9 * len(values)))])),
        "edges": len(values),
    }


def fold_of(edge):
    block = (edge.ia // 50 + edge.ib // 50) % FOLDS
    return int(block)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    _, placed, references, times, _, edges = load_problem()
    output = WORK / "adaptive_cv_results.jsonl"
    completed = set()
    if args.resume and output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            completed.add((row["spacing"], row["scale_rate"], row["fold"]))
    for spacing, scale_rate, fold in itertools.product(SPACINGS, SCALE_RATES, range(FOLDS)):
        if (spacing, scale_rate, fold) in completed:
            continue
        train = [edge for edge in edges if fold_of(edge) != fold]
        test = [edge for edge in edges if fold_of(edge) == fold]
        print(
            f"CV spacing={spacing} scale_rate={scale_rate} fold={fold} train={len(train)} test={len(test)}",
            flush=True,
        )
        try:
            corrected, info = optimise_physical(
                placed,
                train,
                spacing,
                times,
                physical_prior=True,
                loss="gnc",
                rate_prior=1e-3,
                scale_prior=0.3,
                scale_rate_prior=scale_rate,
            )
            row = {
                "spacing": spacing,
                "scale_rate": scale_rate,
                "fold": fold,
                "converged": bool(info["success"]),
                "solver": info,
                "held_out": edge_score(corrected, test),
                "train": edge_score(corrected, train),
            }
        except Exception as error:
            row = {
                "spacing": spacing,
                "scale_rate": scale_rate,
                "fold": fold,
                "converged": False,
                "error": f"{type(error).__name__}: {error}",
            }
        with output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    if len(rows) < len(SPACINGS) * len(SCALE_RATES) * FOLDS:
        return
    candidates = []
    for spacing, scale_rate in itertools.product(SPACINGS, SCALE_RATES):
        selected = [
            row for row in rows if row["spacing"] == spacing and row["scale_rate"] == scale_rate
        ]
        if len(selected) != FOLDS or not all(row["solver"]["success"] for row in selected):
            continue
        scores = [row["held_out"] for row in selected]
        candidates.append(
            {
                "spacing": spacing,
                "scale_rate": scale_rate,
                "cv_median_sigma_r2": float(
                    np.mean([score["median_sigma_r2"] for score in scores])
                ),
                "cv_p90_sigma_r2": float(np.mean([score["p90_sigma_r2"] for score in scores])),
                "cv_trimmed_mean_sigma_r2": float(
                    np.mean([score["trimmed_mean_sigma_r2"] for score in scores])
                ),
                "folds": selected,
            }
        )
    if not candidates:
        raise RuntimeError("no converged cross-validation candidate")
    best = min(candidates, key=lambda row: row["cv_trimmed_mean_sigma_r2"])
    corrected, info = optimise_physical(
        placed,
        edges,
        best["spacing"],
        times,
        physical_prior=True,
        loss="gnc",
        rate_prior=1e-3,
        scale_prior=0.3,
        scale_rate_prior=best["scale_rate"],
    )
    ate = union_ate(corrected, references)
    result = {
        "selection_metric": "mean of fold-level trimmed mean held-out sigma-normalised residual squared",
        "selection_uses_ground_truth": False,
        "candidate_summary": [
            {k: v for k, v in candidate.items() if k != "folds"} for candidate in candidates
        ],
        "selected": {k: v for k, v in best.items() if k != "folds"},
        "converged": bool(info["success"]),
        "union_ate_m": ate,
        "per_session_ate_m": {
            name: own_ate(corrected[i][:, :2], references[i]) for i, name in enumerate(NAMES)
        },
        "existing_incumbent_ate_m": REFERENCE_UNION_ATE,
        "beats_incumbent": bool(ate < REFERENCE_UNION_ATE),
        "solver": info,
        "tuning_status": "selected by geometric CV on tuned SNAIL development set",
    }
    (WORK / "adaptive_backend_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
