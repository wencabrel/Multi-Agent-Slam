from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent


def interval(values):
    return {
        "mean": float(np.mean(values)),
        "ci95_percentile": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
        "median": float(np.median(values)),
    }


def main() -> None:
    frozen = json.loads((WORK / "frozen_routes_result.json").read_text())["results"]
    fused = [row for row in frozen if row["status"] == "fused"]
    methods = ("placement", "generic", "physical")
    arrays = {method: np.array([row["mean_ate_m"][method] for row in fused]) for method in methods}
    rng = np.random.default_rng(21)
    indices = rng.integers(0, len(fused), size=(20000, len(fused)))
    result = {
        "route_pairs": [row["pair"] for row in fused],
        "route_pair_count": len(fused),
        "note": "Nonparametric route-pair bootstrap with 20,000 resamples. Three pairs share three sessions, so intervals are descriptive and not independent-route guarantees.",
        "observed_mean_ate_m": {method: float(arrays[method].mean()) for method in methods},
        "bootstrap": {},
        "paired_differences": {},
    }
    for method in methods:
        samples = arrays[method][indices].mean(axis=1)
        result["bootstrap"][method] = interval(samples)
    for first, second in (
        ("physical", "placement"),
        ("physical", "generic"),
        ("generic", "placement"),
    ):
        observed = arrays[first] - arrays[second]
        samples = observed[indices].mean(axis=1)
        result["paired_differences"][f"{first}-{second}"] = {
            "observed_by_pair_m": observed.tolist(),
            "observed_mean_m": float(observed.mean()),
            **interval(samples),
            "probability_first_worse": float(np.mean(samples > 0)),
        }
    (WORK / "uncertainty_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
