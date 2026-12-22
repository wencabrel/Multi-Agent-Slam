from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

import evaluate as ev

WORK = Path(__file__).resolve().parent
LOOP_FILE = WORK / "loop_measurements.npz"
KEYFRAME_STRIDE = 17
ODOMETRY_TRANSLATION_SIGMA_M = 0.08
ODOMETRY_YAW_SIGMA_RAD = np.radians(5.0)
LOOP_TRANSLATION_SIGMA_M = 0.2
LOOP_YAW_SIGMA_RAD = np.radians(0.2)


def rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def voxel(points: np.ndarray, cell: float = 0.5) -> np.ndarray:
    indices = np.floor(points / cell).astype(np.int64)
    _, selected = np.unique(indices, axis=0, return_index=True)
    return points[np.sort(selected)]


def build_submaps(cache: dict, estimate: dict) -> list[np.ndarray]:
    points = cache["points"]
    offsets = cache["offsets"]
    p = estimate["xy"]
    yaw = np.unwrap(estimate["yaw"])
    count = (len(estimate["t"]) - 1) // KEYFRAME_STRIDE
    maps = []
    for keyframe in range(count):
        start = keyframe * KEYFRAME_STRIDE
        local = []
        for k in range(start, min(start + KEYFRAME_STRIDE, len(estimate["t"]))):
            scan = np.asarray(points[offsets[k] : offsets[k + 1]])
            radius = np.hypot(scan[:, 0], scan[:, 1])
            keep = (np.abs(scan[:, 2]) < 2.5) & (radius > 4.0) & (radius < 90.0)
            xy = scan[keep, :2].astype(np.float64)
            world = xy @ rotation(yaw[k]).T + p[k]
            local.append((world - p[start]) @ rotation(yaw[start]))
        maps.append(np.concatenate(local))
    return maps


def raster(points: np.ndarray, half_size: float = 100.0) -> tuple[np.ndarray, int]:
    size = 256
    ij = np.floor(points + half_size).astype(np.int64)
    valid = (ij >= 0).all(axis=1) & (ij < size).all(axis=1)
    image = np.zeros((size, size), dtype=np.float32)
    image[ij[valid, 0], ij[valid, 1]] = 1.0
    return image, int(valid.sum())


def kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_mean).T @ (target - target_mean))
    correction = np.eye(2)
    correction[1, 1] = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ correction @ u.T
    return r, target_mean - r @ source_mean


def register(
    target: np.ndarray, source: np.ndarray, initial_rotation: np.ndarray, initial_translation: np.ndarray
) -> tuple[float, np.ndarray, float, int, float] | None:
    target_image, target_count = raster(target)
    target_fft = np.fft.rfft2(target_image)
    best_score = -1.0
    best_delta = None
    best_shift = None
    for delta in np.radians(np.arange(-12.0, 12.01, 1.0)):
        transformed = source @ initial_rotation.T @ rotation(delta).T + initial_translation
        source_image, source_count = raster(transformed)
        if source_count < 30:
            continue
        correlation = np.fft.irfft2(
            np.fft.rfft2(source_image).conj() * target_fft, s=(256, 256)
        )
        index = np.unravel_index(np.argmax(correlation), correlation.shape)
        shift = np.asarray(index, dtype=np.int64)
        shift[shift > 128] -= 256
        score = float(correlation[index] / np.sqrt(source_count * target_count))
        if np.linalg.norm(shift) <= 50 and score > best_score:
            best_score, best_delta, best_shift = score, delta, shift
    if best_delta is None:
        return None
    r = rotation(best_delta) @ initial_rotation
    translation = initial_translation + best_shift
    tree = cKDTree(target)
    for maximum_distance in (3.0, 2.0, 1.5, 1.0, 0.7, 0.5):
        transformed = source @ r.T + translation
        distances, indices = tree.query(transformed)
        inliers = distances < maximum_distance
        if inliers.sum() < 30:
            break
        dr, dt = kabsch(transformed[inliers], target[indices[inliers]])
        r = dr @ r
        translation = dr @ translation + dt
    transformed = source @ r.T + translation
    distances, _ = tree.query(transformed)
    inliers = distances < 0.6
    rmse = float(np.sqrt(np.mean(distances[inliers] ** 2))) if inliers.any() else 99.0
    return float(np.arctan2(r[1, 0], r[0, 0])), translation, best_score, int(inliers.sum()), rmse


def detect_loops(cache: dict, estimate: dict, maps: list[np.ndarray]) -> dict:
    count = len(maps)
    t = estimate["t"]
    p = estimate["xy"]
    yaw = np.unwrap(estimate["yaw"])
    pairs = []
    for j in range(60, count, 5):
        previous_t = t[: (j - 50) * KEYFRAME_STRIDE : KEYFRAME_STRIDE]
        previous_p = p[: (j - 50) * KEYFRAME_STRIDE : KEYFRAME_STRIDE]
        current_t = t[j * KEYFRAME_STRIDE]
        current_p = p[j * KEYFRAME_STRIDE]
        candidates = np.flatnonzero(
            (np.abs(current_t - previous_t) > 60.0)
            & (np.linalg.norm(previous_p - current_p, axis=1) < 60.0)
        )
        pairs.extend((int(i), j) for i in candidates[::5])
    measurements = []
    started = time.time()
    for number, (i, j) in enumerate(pairs):
        frame_i = i * KEYFRAME_STRIDE
        frame_j = j * KEYFRAME_STRIDE
        r0 = rotation(yaw[frame_i]).T @ rotation(yaw[frame_j])
        t0 = rotation(yaw[frame_i]).T @ (p[frame_j] - p[frame_i])
        result = register(maps[i], maps[j], r0, t0)
        if result is not None:
            angle, translation, score, inliers, rmse = result
            measurements.append([i, j, angle, translation[0], translation[1], score, inliers, rmse])
        if number % 25 == 0:
            print(f"registered {number}/{len(pairs)} candidates", flush=True)
    array = np.asarray(measurements, dtype=np.float64)
    np.savez(LOOP_FILE, measurements=array)
    return {
        "candidates": len(pairs),
        "registrations": len(array),
        "elapsed_s": time.time() - started,
    }


def load_loops() -> np.ndarray:
    measurements = np.load(LOOP_FILE)["measurements"]
    accepted = (
        (measurements[:, 6] >= 800)
        & (measurements[:, 5] >= 0.025)
        & (measurements[:, 7] < 0.3)
    )
    return measurements[accepted]


def solve_pose_graph(estimate: dict, loops: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
    count = (len(estimate["t"]) - 1) // KEYFRAME_STRIDE
    indices = np.arange(count) * KEYFRAME_STRIDE
    initial_p = estimate["xy"][indices]
    initial_yaw = np.unwrap(estimate["yaw"])[indices]
    p = initial_p.copy()
    yaw = initial_yaw.copy()
    odometry = np.column_stack(
        [initial_p[1:] - initial_p[:-1], initial_yaw[1:] - initial_yaw[:-1]]
    )
    initial_rotations = np.stack([rotation(angle) for angle in initial_yaw[:-1]])
    odometry[:, :2] = np.einsum("nji,nj->ni", initial_rotations, odometry[:, :2])
    final_residuals = []

    def add_factor(i, j, measurement, sigma_t, sigma_yaw, rows, columns, values, b, robust):
        ri = rotation(yaw[i])
        measured_translation = measurement[:2]
        error = p[j] - p[i] - ri @ measured_translation
        error_yaw = wrap(yaw[j] - yaw[i] - measurement[2])
        jacobian = np.zeros((3, 6))
        jacobian[:2, :2] = -np.eye(2)
        jacobian[:2, 3:5] = np.eye(2)
        jacobian[:2, 2] = -ri @ np.array([[0.0, -1.0], [1.0, 0.0]]) @ measured_translation
        jacobian[2, 2] = -1.0
        jacobian[2, 5] = 1.0
        robust_weight = 1.0
        if robust:
            robust_weight = min(
                1.0,
                3.0 / max(np.linalg.norm(error), 1e-9),
                np.radians(1.0) / max(abs(error_yaw), 1e-9),
            )
        weight = np.diag(
            [
                robust_weight / sigma_t**2,
                robust_weight / sigma_t**2,
                robust_weight / sigma_yaw**2,
            ]
        )
        state_indices = np.array([3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2])
        local_hessian = jacobian.T @ weight @ jacobian
        rows.extend(np.repeat(state_indices, 6))
        columns.extend(np.tile(state_indices, 6))
        values.extend(local_hessian.ravel())
        b[state_indices] += jacobian.T @ weight @ np.r_[error, error_yaw]

    for _ in range(12):
        rows, columns, values = [], [], []
        b = np.zeros(3 * count)
        for i in range(count - 1):
            add_factor(
                i,
                i + 1,
                odometry[i],
                ODOMETRY_TRANSLATION_SIGMA_M,
                ODOMETRY_YAW_SIGMA_RAD,
                rows,
                columns,
                values,
                b,
                False,
            )
        for loop in loops:
            measurement = np.array([loop[3], loop[4], loop[2]])
            add_factor(
                int(loop[0]),
                int(loop[1]),
                measurement,
                LOOP_TRANSLATION_SIGMA_M,
                LOOP_YAW_SIGMA_RAD,
                rows,
                columns,
                values,
                b,
                True,
            )
        for k in range(3):
            rows.append(k)
            columns.append(k)
            values.append(1e8)
        hessian = coo_matrix((values, (rows, columns)), shape=(3 * count, 3 * count)).tocsr()
        delta = spsolve(hessian, -b)
        p += delta.reshape(count, 3)[:, :2]
        yaw += delta.reshape(count, 3)[:, 2]
    for loop in loops:
        i, j = int(loop[0]), int(loop[1])
        residual = p[j] - p[i] - rotation(yaw[i]) @ loop[3:5]
        final_residuals.append(float(np.linalg.norm(residual)))
    return p, yaw, final_residuals


def reconstruct(estimate: dict, optimized_p: np.ndarray, optimized_yaw: np.ndarray) -> np.ndarray:
    count = len(optimized_p)
    indices = np.arange(count) * KEYFRAME_STRIDE
    initial_p = estimate["xy"][indices]
    initial_yaw = np.unwrap(estimate["yaw"])[indices]
    yaw_correction = optimized_yaw - initial_yaw
    correction_rotations = np.stack([rotation(angle) for angle in yaw_correction])
    translation_correction = optimized_p - np.einsum(
        "nij,nj->ni", correction_rotations, initial_p
    )
    xy = estimate["xy"].copy()
    for k in range(count - 1):
        start = k * KEYFRAME_STRIDE
        end = (k + 1) * KEYFRAME_STRIDE
        for frame in range(start, end):
            weight = (frame - start) / KEYFRAME_STRIDE
            angle = yaw_correction[k] * (1 - weight) + yaw_correction[k + 1] * weight
            translation = (
                translation_correction[k] * (1 - weight)
                + translation_correction[k + 1] * weight
            )
            xy[frame] = estimate["xy"][frame] @ rotation(angle).T + translation
    tail = (count - 1) * KEYFRAME_STRIDE
    xy[tail:] = estimate["xy"][tail:] @ rotation(yaw_correction[-1]).T + translation_correction[-1]
    return xy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-loops", action="store_true")
    args = parser.parse_args()
    with np.load(ev.CACHE) as cache_file:
        cache = {key: cache_file[key] for key in cache_file.files}
    estimate = ev.integrate_front_end(cache, "gyro")
    if args.reuse_loops:
        detection = {"reused": str(LOOP_FILE)}
    else:
        maps = build_submaps(cache, estimate)
        detection = detect_loops(cache, estimate, maps)
    loops = load_loops()
    optimized_p, optimized_yaw, loop_residuals = solve_pose_graph(estimate, loops)
    xy = reconstruct(estimate, optimized_p, optimized_yaw)

    gt_xy, valid, gt = ev.reference_xy(estimate["t"])
    metric = ev.horizontal_ate(xy[valid], gt_xy[valid])
    baseline = ev.horizontal_ate(estimate["xy"][valid], gt_xy[valid])
    np.savez(
        WORK / "final_trajectory.npz",
        t=estimate["t"][valid],
        estimated_xy=xy[valid],
        reference_xy=gt_xy[valid],
        aligned_xy=metric["aligned_xy"],
        errors_m=metric["errors_m"],
        keyframe_indices=np.arange(len(optimized_p)) * KEYFRAME_STRIDE,
        keyframe_optimized_xy=optimized_p,
        keyframe_optimized_yaw=optimized_yaw,
        loop_measurements=loops,
    )
    result = {
        "sequence": ev.SEQUENCE,
        "radar": "Continental ARS548",
        "radar_topic": "/ars548",
        "imu": "MTi3DK",
        "imu_topic": "/mti3dk/imu",
        "method": "Doppler/gyro front end, verified geometric loop closures, robust SE(2) pose graph",
        "ground_truth": str(ev.GT.relative_to(ev.REPO)),
        "ground_truth_used_by_front_end": False,
        "radar_frames_scored": int(valid.sum()),
        "horizontal_path_m": float(np.linalg.norm(np.diff(gt[:, 1:3], axis=0), axis=1).sum()),
        "timestamp_rule": "radar header stamps; linear ground-truth XY interpolation; no extrapolation",
        "alignment": metric["alignment"],
        "baseline_ate_m": baseline["ate_m"],
        "ate_m": metric["ate_m"],
        "target_ate_m": 2.10,
        "target_met": bool(metric["ate_m"] <= 2.10),
        "mean_m": metric["mean_m"],
        "median_m": metric["median_m"],
        "p95_m": metric["p95_m"],
        "max_m": metric["max_m"],
        "final_m": metric["final_m"],
        "loop_candidates": detection,
        "accepted_loop_factors": int(len(loops)),
        "loop_translation_residual_median_m": float(np.median(loop_residuals)),
        "loop_translation_residual_max_m": float(np.max(loop_residuals)),
        "odometry_translation_sigma_m": ODOMETRY_TRANSLATION_SIGMA_M,
        "odometry_yaw_sigma_deg": float(np.degrees(ODOMETRY_YAW_SIGMA_RAD)),
        "loop_translation_sigma_m": LOOP_TRANSLATION_SIGMA_M,
        "loop_yaw_sigma_deg": float(np.degrees(LOOP_YAW_SIGMA_RAD)),
    }
    ev.dump_json(WORK / "final_results.json", result)


if __name__ == "__main__":
    main()
