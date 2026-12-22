from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from core.fusion.cluster_matching import refine_transform

REPO = Path(__file__).resolve().parents[2]
W7 = (-3, -2, -1, 0, 1, 2, 3)
PAIRS = (
    ("R", "S"),
    ("S", "R"),
    ("R", "D"),
    ("D", "R"),
    ("S", "D"),
    ("D", "S"),
    ("R", "R"),
    ("S", "S"),
    ("D", "D"),
)
K_CAND = 30
N_BEST = 5
AGREE_M = 10.0
MIN_GAP = 30


def load_geometry():
    path = REPO / "core/descriptors/place_recognition.py"
    spec = importlib.util.spec_from_file_location("audit_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def windows_points(session: dict, cap: int) -> list[np.ndarray]:
    out = []
    for i in range(len(session["cnt"])):
        rotation, position = session["R"][i], session["p"][i]
        window = []
        for offset in W7:
            j = i + 5 * offset
            if 0 <= j < len(session["cnt"]) and session["cnt"][j]:
                points = session["pts"][j, : min(cap, session["cnt"][j])]
                window.append(
                    (((points @ session["R"][j].T + session["p"][j]) - position) @ rotation)[:, :2]
                )
        out.append(np.concatenate(window) if window else np.zeros((0, 2)))
    return out


def constraints(windows_a, windows_b, distances, database, geometry):
    out = []
    for query in range(len(distances)):
        wa = windows_a[query]
        result = []
        for candidate in np.argsort(distances[query])[: min(K_CAND, len(windows_b))]:
            score, transform = geometry.verify_bev(wa, windows_b[candidate], device="cuda")
            translation = np.array([transform[0, 2], transform[1, 2], 0.0])
            implied = database["p"][candidate][:2] + (database["R"][candidate] @ translation)[:2]
            result.append((score, implied, int(candidate), transform))
        scores = np.array([item[0] for item in result])
        result.sort(key=lambda item: -item[0])
        score, implied, candidate, transform = result[0]
        contrast = (score - np.median(scores)) / (
            1.4826 * np.median(np.abs(scores - np.median(scores))) + 1e-6
        )
        agreement = int(
            sum(np.linalg.norm(item[1] - implied) <= AGREE_M for item in result[:N_BEST])
        )
        transform = refine_transform(wa, windows_b[candidate], transform)
        z = np.array(
            [transform[0, 2], transform[1, 2], np.arctan2(transform[1, 0], transform[0, 0])]
        )
        out.append((query, candidate, z, float(score), float(contrast), agreement))
    return out


def ring(window):
    radius = np.hypot(window[:, 0], window[:, 1])
    bins = np.minimum((radius / 10.0).astype(int), 9)
    return np.log1p(np.bincount(bins, minlength=10)[:10].astype(float))


def normalise(features):
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-6)
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    geometry = load_geometry()
    for pair, (a, b) in enumerate(PAIRS):
        session_a = dict(np.load(args.data / f"snail_{a}.npz"))
        session_b = dict(np.load(args.data / f"snail_{b}.npz"))
        features_a = normalise(np.stack([ring(w) for w in windows_points(session_a, 512)]))
        features_b = normalise(np.stack([ring(w) for w in windows_points(session_b, 512)]))
        distances = 1.0 - features_a @ features_b.T
        if a == b:
            indices = np.arange(len(distances))
            distances = np.where(
                np.abs(indices[:, None] - indices[None, :]) >= MIN_GAP, distances, np.inf
            )
        output = constraints(
            windows_points(session_a, 128),
            windows_points(session_b, 128),
            distances,
            session_b,
            geometry,
        )
        np.savez(
            args.data / f"constraints_128_{a}__{b}.npz",
            q=[item[0] for item in output],
            k=[item[1] for item in output],
            z=np.array([item[2] for item in output]).reshape(-1, 3),
            s=[item[3] for item in output],
            contrast=[item[4] for item in output],
            agree=[item[5] for item in output],
        )
        print(f"{a}->{b}: {len(output)} queries", flush=True)


if __name__ == "__main__":
    main()
