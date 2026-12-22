from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend import optimise_physical
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import relative, wrap
from run_factorial import NAMES, REFERENCE_UNION_ATE, load_problem, own_ate, union_ate

WORK = Path(__file__).resolve().parent


def validation_score(poses, edges):
    values = []
    for edge in edges:
        residual = relative(poses[edge.pa][edge.ia], poses[edge.pb][edge.ib]) - edge.z
        residual[2] = wrap(residual[2])
        scaled = residual / np.array([edge.st, edge.st, edge.sr])
        values.append(float(np.sum(scaled**2)))
    values = np.sort(values)
    return float(np.mean(values[: max(1, int(0.9 * len(values)))]))


def estimate(placed, times, initial_edges, validation_edges=None, max_iterations=6):
    sigmas = {"same": [1.39, np.radians(0.91)], "opp": [1.39, np.radians(0.91)]}
    records = []
    for iteration in range(max_iterations):
        edges = [
            Edge(
                edge.pa,
                edge.ia,
                edge.pb,
                edge.ib,
                edge.z,
                *sigmas["opp" if abs(edge.z[2]) > np.pi / 2 else "same"],
            )
            for edge in initial_edges
        ]
        corrected, keep, info = optimise_physical(
            placed,
            edges,
            50,
            times,
            physical_prior=True,
            loss="gnc",
            rate_prior=1e-3,
            scale_prior=0.3,
            scale_rate_prior=0.03,
            return_weights=True,
            return_linearization=True,
        )
        _, residual, jacobian = info.pop("linearization")
        raw = np.array(
            [relative(corrected[e.pa][e.ia], corrected[e.pb][e.ib]) - e.z for e in edges]
        )
        raw[:, 2] = wrap(raw[:, 2])
        kept_indices = np.flatnonzero(keep)
        nodo = info["nodo"]
        edge_jacobian = jacobian[nodo:].reshape(-1, 3, jacobian.shape[1])[kept_indices]
        leverage = np.zeros((len(kept_indices), 3))
        for k in range(3):
            jk = edge_jacobian[:, k, :]
            leverage[:, k] = np.clip(
                np.einsum("ij,jk,ik->i", jk, np.linalg.pinv(jk.T @ jk), jk), 0.0, 0.999
            )
        changes = []
        update = {}
        for class_name in ("same", "opp"):
            class_mask = np.array(
                [
                    (abs(edges[index].z[2]) > np.pi / 2) == (class_name == "opp")
                    for index in kept_indices
                ]
            )
            if class_mask.sum() < 5:
                update[class_name] = sigmas[class_name]
                continue
            raw_kept = raw[kept_indices][class_mask]
            current = np.asarray(sigmas[class_name])
            scaled = raw_kept / np.array([current[0], current[0], current[1]])
            lev = leverage[class_mask]
            redundancy = np.maximum(1 - lev, 1e-3).sum(axis=0)
            factors = np.sqrt(
                [
                    np.sum(scaled[:, :2] ** 2) / redundancy[:2].sum(),
                    np.sum(scaled[:, 2] ** 2) / redundancy[2],
                ]
            )
            factors = np.clip(factors, 0.5, 2.0)
            updated = current * factors
            updated[0] = np.clip(updated[0], 0.3, 10.0)
            updated[1] = np.clip(updated[1], np.radians(0.1), np.radians(10.0))
            update[class_name] = updated.tolist()
            changes.extend(np.abs(np.log(factors)).tolist())
        record = {
            "iteration": iteration + 1,
            "corrected": corrected,
            "kept_edges": int(keep.sum()),
            "sigmas": {
                name: [value[0], float(np.degrees(value[1]))]
                for name, value in sigmas.items()
            },
            "max_abs_log_scale_change": float(max(changes)),
            "solver_success": info["success"],
            "relative_optimality": info["relative_optimality"],
            "solver": info,
        }
        if validation_edges:
            record["validation_trimmed_mean_sigma_r2"] = validation_score(
                corrected, validation_edges
            )
        records.append(record)
        sigmas = update
        if max(changes) < 0.01:
            break
    return records


def public_record(record):
    return {key: value for key, value in record.items() if key not in ("corrected", "solver")}


def main() -> None:
    _, placed, references, times, _, initial_edges = load_problem()
    records = estimate(placed, times, initial_edges)
    corrected = records[-1]["corrected"]
    result = {
        "method": "physical field with iterated leverage-corrected edge variance components and GNC",
        "iterations": [public_record(record) for record in records],
        "union_ate_m": union_ate(corrected, references),
        "per_session_ate_m": {
            name: own_ate(corrected[i][:, :2], references[i]) for i, name in enumerate(NAMES)
        },
        "incumbent_ate_m": REFERENCE_UNION_ATE,
        "beats_incumbent": bool(union_ate(corrected, references) < REFERENCE_UNION_ATE),
        "selection_uses_ground_truth": False,
        "tuning_status": "variance estimated on tuned SNAIL development edges",
    }
    (WORK / "variance_physical_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
