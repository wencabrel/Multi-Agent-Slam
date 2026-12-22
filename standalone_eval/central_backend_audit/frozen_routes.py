from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend import optimise_generic, optimise_physical
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import compose, inverse, relative
from core.fusion.cluster_matching import refine_transform
from prepare_snail import load_geometry, normalise, ring, windows_points
from run_factorial import own_ate

WORK = Path(__file__).resolve().parent
REPO = WORK.parents[1]
CACHE = WORK / "inputs/superdr"
NAMES = ("building2", "parking2", "straight")
PAIRS = ((0, 1), (0, 2), (1, 2))
MAXP = 512
PER_FRAME = 24


def proto_keyframes(p, spacing=10.0):
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.unique(np.searchsorted(path, np.arange(0.0, path[-1] + 1e-9, spacing)))


def session(seq):
    z = np.load(CACHE / f"superdr_{seq}_ro.npz")
    pts, off, rotation, position, t = z["pts"], z["offsets"], z["R"], z["p"], z["t"]
    keyframes = proto_keyframes(position)
    n, frames = len(keyframes), len(rotation)
    segments = np.r_[keyframes, frames]
    rng = np.random.default_rng(0)
    subsampled = []
    for f in range(frames):
        points = pts[off[f] : off[f + 1], :3]
        if len(points) > PER_FRAME:
            points = points[rng.choice(len(points), PER_FRAME, replace=False)]
        subsampled.append(points @ rotation[f].T + position[f])
    out, counts = np.zeros((n, MAXP, 3), np.float32), np.zeros(n, np.int32)
    for i in range(n):
        lo = segments[max(0, i - 2)]
        hi = segments[min(n - 1, i + 2) + 1]
        window = np.concatenate(subsampled[lo:hi])
        local = (window - position[keyframes[i]]) @ rotation[keyframes[i]]
        local = local[np.abs(local[:, 2]) <= 3.0]
        local = local[rng.permutation(len(local))][:MAXP]
        out[i, : len(local)] = local
        counts[i] = len(local)
    pose = np.column_stack(
        [
            position[keyframes, 0],
            position[keyframes, 1],
            np.arctan2(rotation[keyframes, 1, 0], rotation[keyframes, 0, 0]),
        ]
    )
    return {
        "pts": out,
        "cnt": counts,
        "R": rotation[keyframes],
        "p": position[keyframes],
        "t": t[keyframes],
        "pose": pose,
    }


def candidates(query_windows, database_windows, distances, geometry):
    output = []
    for query in range(len(distances)):
        result = []
        for candidate in np.argsort(distances[query])[: min(60, len(database_windows))]:
            score, transform = geometry.verify_bev(
                query_windows[query], database_windows[candidate], device="cuda"
            )
            result.append((float(score), int(candidate), transform))
        result.sort(key=lambda item: -item[0])
        for score, candidate, transform in result[:5]:
            transform = refine_transform(
                query_windows[query], database_windows[candidate], transform
            )
            z = np.array(
                [transform[0, 2], transform[1, 2], np.arctan2(transform[1, 0], transform[0, 0])]
            )
            output.append((query, candidate, z, score))
    return output


def place_by_votes(poses, hypotheses, tolerance_m=10.0, tolerance_deg=8.0):
    current, target, query_ids, scores, edge_list = [], [], [], [], []
    query_map = {}
    for edge in hypotheses:
        if edge[0] == 1 and edge[2] == 0:
            current.append(poses[1][edge[1]])
            target.append(compose(poses[0][edge[3]], inverse(edge[4])))
        elif edge[2] == 1 and edge[0] == 0:
            current.append(poses[1][edge[3]])
            target.append(compose(poses[0][edge[1]], edge[4]))
        else:
            continue
        query_ids.append(query_map.setdefault((edge[2], edge[3]), len(query_map)))
        scores.append(edge[5])
        edge_list.append(edge[:5])
    if not current:
        return poses, 0, []
    current, target = np.asarray(current), np.asarray(target)
    query_ids, scores = np.asarray(query_ids), np.asarray(scores)
    delta = (target[:, 2] - current[:, 2] + np.pi) % (2 * np.pi) - np.pi
    c, s = np.cos(delta), np.sin(delta)
    translation = target[:, :2] - np.stack(
        [c * current[:, 0] - s * current[:, 1], s * current[:, 0] + c * current[:, 1]], axis=1
    )
    best_count, best_key, best_mask = 0, (-1, -1.0), None
    for i in range(len(current)):
        x = c[i] * current[:, 0] - s[i] * current[:, 1] + translation[i, 0]
        y = s[i] * current[:, 0] + c[i] * current[:, 1] + translation[i, 1]
        mask = (np.hypot(x - target[:, 0], y - target[:, 1]) < tolerance_m) & (
            np.abs((current[:, 2] + delta[i] - target[:, 2] + np.pi) % (2 * np.pi) - np.pi)
            < np.radians(tolerance_deg)
        )
        count = len(np.unique(query_ids[mask]))
        score = sum(scores[mask & (query_ids == q)].max() for q in np.unique(query_ids[mask]))
        if (count, score) > best_key:
            best_count, best_key, best_mask = count, (count, score), mask
    selected = []
    for query in np.unique(query_ids[best_mask]):
        indices = np.nonzero(best_mask & (query_ids == query))[0]
        selected.append(indices[np.argmax(scores[indices])])
    selected = np.asarray(selected)
    delta_final = float(np.angle(np.exp(1j * delta[selected]).mean()))
    c, s = np.cos(delta_final), np.sin(delta_final)
    translation_final = (
        target[selected, :2]
        - np.stack(
            [
                c * current[selected, 0] - s * current[selected, 1],
                s * current[selected, 0] + c * current[selected, 1],
            ],
            axis=1,
        )
    ).mean(axis=0)
    placed = [p.copy() for p in poses]
    placed[1][:, :2] = placed[1][:, :2] @ np.array([[c, s], [-s, c]]) + translation_final
    placed[1][:, 2] = (placed[1][:, 2] + delta_final + np.pi) % (2 * np.pi) - np.pi
    return placed, best_count, [edge_list[i] for i in selected]


def reference(seq, times):
    ref = np.load(REPO / f"outputs/phase65/ref_{seq}.npz")
    valid = (times >= ref["t"][0]) & (times <= ref["t"][-1])
    xy = np.column_stack([np.interp(times, ref["t"], ref["T"][:, k, 3]) for k in (0, 1)])
    return xy, valid


def main() -> None:
    sessions = [session(name) for name in NAMES]
    geometry = load_geometry()
    results = []
    for a, b in PAIRS:
        pair_names = (NAMES[a], NAMES[b])
        hypotheses = []
        for ia, ib in ((a, b), (b, a)):
            sa, sb = sessions[ia], sessions[ib]
            features_a = normalise(np.stack([ring(w) for w in windows_points(sa, 512)]))
            features_b = normalise(np.stack([ring(w) for w in windows_points(sb, 512)]))
            distances = 1.0 - features_a @ features_b.T
            local = 0 if ia == a else 1
            other = 1 - local
            found = candidates(
                windows_points(sa, 128), windows_points(sb, 128), distances, geometry
            )
            hypotheses.extend((other, int(k), local, int(q), z, score) for q, k, z, score in found)
        poses = [sessions[a]["pose"].copy(), sessions[b]["pose"].copy()]
        placed, support, selected = place_by_votes(poses, hypotheses)
        result = {"pair": pair_names, "hypotheses": len(hypotheses), "support": support}
        if support < 12:
            result["status"] = "insufficient evidence"
            results.append(result)
            print(json.dumps(result), flush=True)
            continue
        times = [sessions[a]["t"], sessions[b]["t"]]
        edges = [Edge(e[0], e[1], e[2], e[3], e[4], 1.39, np.radians(0.91)) for e in selected]
        odometry = [
            [
                (k, k + 1, relative(p[k], p[k + 1]), 0.141, np.radians(0.578))
                for k in range(len(p) - 1)
            ]
            for p in poses
        ]
        physical, physical_info = optimise_physical(
            placed, edges, 50, times, physical_prior=True, loss="gnc"
        )
        generic, generic_info = optimise_generic(
            placed, odometry, edges, 50, field_prior=(10.0, np.radians(1.0)), loss="gnc"
        )
        refs, valids = zip(
            *(reference(name, sessions[i]["t"]) for i, name in zip((a, b), pair_names))
        )
        result.update(
            {
                "status": "fused",
                "edges": len(edges),
                "placement_ate_m": {
                    pair_names[i]: own_ate(placed[i][valids[i], :2], refs[i][valids[i]])
                    for i in range(2)
                },
                "generic_ate_m": {
                    pair_names[i]: own_ate(generic[i][valids[i], :2], refs[i][valids[i]])
                    for i in range(2)
                },
                "physical_ate_m": {
                    pair_names[i]: own_ate(physical[i][valids[i], :2], refs[i][valids[i]])
                    for i in range(2)
                },
                "generic_converged": bool(generic_info["success"]),
                "physical_converged": bool(physical_info["success"]),
                "physical_solver": physical_info,
            }
        )
        result["mean_ate_m"] = {
            method: float(np.mean(list(result[f"{method}_ate_m"].values())))
            for method in ("placement", "generic", "physical")
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    output = {
        "frozen_config": "frozen_config.json",
        "dataset": "Super4DR",
        "routes": list(NAMES),
        "route_status": "untouched by this standalone backend study",
        "results": results,
    }
    (WORK / "frozen_routes_result.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
