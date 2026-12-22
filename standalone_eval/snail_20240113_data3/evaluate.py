from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

WORK = Path(__file__).resolve().parent
REPO = WORK.parents[1]
SEQUENCE = "20240113/data3"
BAG = REPO / "data/snail_radar" / f"{SEQUENCE}.bag"
GT = REPO / "data/snail_radar/full_trajs" / SEQUENCE / "utm50r_T_xt32.txt"
CACHE = WORK / "ars548_mti3dk_cache.npz"

BODY_R_XT32 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
X36D_R_XT32 = np.array(
    [
        [-0.001402106, -0.999967799, 0.007901562],
        [0.999997759, -0.001414596, -0.001575345],
        [0.001586472, 0.007899336, 0.999967541],
    ]
)
X36D_R_ARS548 = np.array(
    [
        [0.998536832685765, 0.0494527313667313, -0.0218774114156895],
        [-0.0494029253854064, 0.998774972684787, 0.00281156573196022],
        [0.0219896505939817, -0.0017266438170843, 0.999756707388295],
    ]
)
XT32_R_MTI3DK = np.array(
    [
        [-0.099438, -0.992995, -0.063813],
        [0.994106, -0.101923, 0.036942],
        [-0.043187, -0.059763, 0.997278],
    ]
)
BODY_R_X36D = BODY_R_XT32 @ X36D_R_XT32.T
BODY_R_ARS548 = BODY_R_X36D @ X36D_R_ARS548
BODY_R_MTI3DK = BODY_R_XT32 @ XT32_R_MTI3DK.T
ARS548_R_MTI3DK = BODY_R_ARS548.T @ BODY_R_MTI3DK


def dump_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps(value, sort_keys=True), flush=True)


def align_se2(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    src = source - source_mean
    dst = target - target_mean
    u, _, vt = np.linalg.svd(src.T @ dst)
    correction = np.eye(2)
    correction[1, 1] = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ correction @ u.T
    translation = target_mean - rotation @ source_mean
    aligned = source @ rotation.T + translation
    return aligned, rotation, translation


def horizontal_ate(estimate: np.ndarray, reference: np.ndarray) -> dict:
    aligned, rotation, translation = align_se2(estimate, reference)
    errors = np.linalg.norm(aligned[:, :2] - reference[:, :2], axis=1)
    return {
        "ate_m": float(np.sqrt(np.mean(errors**2))),
        "mean_m": float(errors.mean()),
        "median_m": float(np.median(errors)),
        "p95_m": float(np.percentile(errors, 95)),
        "max_m": float(errors.max()),
        "final_m": float(errors[-1]),
        "samples": int(len(errors)),
        "alignment": "rigid SE(2): translation and yaw, no scale correction",
        "rotation_rad": rotation,
        "translation_m": translation,
        "errors_m": errors,
        "aligned_xy": aligned,
    }


def reference_xy(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt = np.loadtxt(GT)
    gt_t = gt[:, 0]
    valid = (t >= gt_t[0]) & (t <= gt_t[-1])
    xy = np.column_stack([np.interp(t, gt_t, gt[:, k]) for k in (1, 2)])
    return xy, valid, gt


def trapezoid_xy(t: np.ndarray, velocity_xy: np.ndarray) -> np.ndarray:
    p = np.zeros((len(t), 2), dtype=np.float64)
    dt = np.diff(t)
    increments = 0.5 * (velocity_xy[:-1] + velocity_xy[1:]) * dt[:, None]
    p[1:] = np.cumsum(increments, axis=0)
    return p


def simulate() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 600.0, 0.05)
    speed = 4.0 + 0.6 * np.sin(t / 31.0)
    speed[t < 5.0] = 0.0
    yaw_rate = 0.09 * np.sin(t / 43.0) + 0.025 * np.sin(t / 11.0)
    yaw_rate[t < 5.0] = 0.0
    yaw = np.r_[0.0, np.cumsum(0.5 * (yaw_rate[:-1] + yaw_rate[1:]) * np.diff(t))]
    world_velocity = np.column_stack([speed * np.cos(yaw), speed * np.sin(yaw)])
    truth = trapezoid_xy(t, world_velocity)
    radar_velocity = np.column_stack([speed, np.zeros(len(t))])
    radar_velocity += rng.normal(0.0, 0.008, radar_velocity.shape)
    gyro = yaw_rate + rng.normal(0.0, 0.00003, len(t))
    gyro += np.array(0.0025)
    stationary = t < 5.0
    estimated_yaw_rate = gyro - gyro[stationary].mean()
    estimated_yaw = np.r_[
        0.0,
        np.cumsum(0.5 * (estimated_yaw_rate[:-1] + estimated_yaw_rate[1:]) * np.diff(t)),
    ]
    estimated_world_velocity = np.column_stack(
        [
            radar_velocity[:, 0] * np.cos(estimated_yaw),
            radar_velocity[:, 0] * np.sin(estimated_yaw),
        ]
    )
    estimate = trapezoid_xy(t, estimated_world_velocity)
    metric = horizontal_ate(estimate, truth)

    angle = 0.73
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    shifted = truth @ rotation.T + np.array([120.0, -45.0])
    alignment_check = horizontal_ate(shifted, truth)
    result = {
        "status": "simulation_only",
        "duration_s": float(t[-1]),
        "path_m": float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()),
        "synthetic_front_end_ate_m": metric["ate_m"],
        "alignment_recovery_ate_m": alignment_check["ate_m"],
        "horizontal_only": True,
        "target_ate_m": 2.10,
        "synthetic_target_met": bool(metric["ate_m"] <= 2.10),
    }
    dump_json(WORK / "simulation.json", result)


def point_fields(message) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fields = {field.name: field.offset for field in message.fields}
    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "doppler", "intensity", "doppler_std"],
            "formats": ["<f4"] * 6,
            "offsets": [
                fields[name] for name in ("x", "y", "z", "doppler", "intensity", "doppler_std")
            ],
            "itemsize": message.point_step,
        }
    )
    points = np.frombuffer(message.data, dtype=dtype, count=message.width * message.height)
    xyz = np.column_stack([points["x"], points["y"], points["z"]]).astype(np.float64)
    return (
        xyz,
        points["doppler"].astype(np.float64),
        points["intensity"].astype(np.float64),
        points["doppler_std"].astype(np.float64),
    )


def estimate_velocity(xyz: np.ndarray, doppler: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.linalg.norm(xyz, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        azimuth = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        elevation = np.degrees(np.arcsin(np.clip(xyz[:, 2] / rng, -1.0, 1.0)))
    valid = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(doppler)
        & (rng > 0.7)
        & (rng < 250.0)
        & (np.abs(azimuth) <= 60.0)
        & (np.abs(elevation) <= 20.0)
    )
    keep = valid.copy()
    velocity = np.full(3, np.nan)
    for _ in range(4):
        if keep.sum() < 12:
            return velocity, np.zeros(len(xyz), dtype=bool), float("nan")
        unit = xyz[keep] / rng[keep, None]
        normal = unit.T @ unit
        eigenvalues = np.linalg.eigvalsh(normal)
        if eigenvalues[0] < 1e-5 * eigenvalues[-1]:
            return velocity, np.zeros(len(xyz), dtype=bool), float("nan")
        velocity = np.linalg.solve(normal, unit.T @ (-doppler[keep]))
        residual = np.abs(xyz / rng[:, None] @ velocity + doppler)
        sigma = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        threshold = max(3.0 * sigma, 0.12)
        updated = valid & (residual <= threshold)
        if np.array_equal(updated, keep):
            break
        keep = updated
    residual = np.abs(xyz / rng[:, None] @ velocity + doppler)
    return (
        velocity,
        keep,
        float(1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))),
    )


def extract() -> None:
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS1_NOETIC)
    imu_rows = []
    radar_t = []
    velocities = []
    sigmas = []
    counts = []
    points = []
    offsets = [0]
    duplicate_radar_stamps = 0
    started = time.time()
    with Reader(BAG) as reader:
        for topic in ("/mti3dk/imu", "/ars548"):
            connections = [c for c in reader.connections if c.topic == topic]
            if not connections:
                raise FileNotFoundError(f"{BAG}: missing {topic}")
            for connection, _, raw in reader.messages(connections=connections):
                message = typestore.deserialize_ros1(raw, connection.msgtype)
                stamp = message.header.stamp
                timestamp = stamp.sec + stamp.nanosec * 1e-9
                if topic == "/mti3dk/imu":
                    q = message.orientation
                    w = message.angular_velocity
                    a = message.linear_acceleration
                    imu_rows.append([timestamp, q.x, q.y, q.z, q.w, w.x, w.y, w.z, a.x, a.y, a.z])
                    continue
                xyz, doppler, intensity, doppler_std = point_fields(message)
                if radar_t and timestamp <= radar_t[-1]:
                    if timestamp == radar_t[-1]:
                        duplicate_radar_stamps += 1
                        continue
                    raise ValueError("out-of-order ARS548 header timestamps")
                velocity, inliers, sigma = estimate_velocity(xyz, doppler)
                radar_t.append(timestamp)
                velocities.append(velocity)
                sigmas.append(sigma)
                counts.append(int(inliers.sum()))
                selected = (
                    inliers & (np.abs(xyz[:, 2]) <= 4.0) & (np.linalg.norm(xyz, axis=1) <= 150.0)
                )
                static_points = np.column_stack(
                    [xyz[selected], intensity[selected], doppler_std[selected]]
                ).astype(np.float32)
                points.append(static_points)
                offsets.append(offsets[-1] + len(static_points))
    imu = np.asarray(imu_rows, dtype=np.float64)
    radar_t = np.asarray(radar_t, dtype=np.float64)
    if np.any(np.diff(imu[:, 0]) <= 0) or np.any(np.diff(radar_t) <= 0):
        raise ValueError("sensor timestamps are not strictly increasing")
    np.savez(
        CACHE,
        t=radar_t,
        velocity=np.asarray(velocities),
        doppler_sigma=np.asarray(sigmas),
        n_inliers=np.asarray(counts),
        points=np.concatenate(points),
        offsets=np.asarray(offsets, dtype=np.int64),
        imu_t=imu[:, 0],
        imu_quat=imu[:, 1:5],
        imu_gyro=imu[:, 5:8],
        imu_acc=imu[:, 8:11],
    )
    dump_json(
        WORK / "extraction.json",
        {
            "sequence": SEQUENCE,
            "radar": "ARS548 /ars548",
            "imu": "MTi3DK /mti3dk/imu",
            "radar_frames": len(radar_t),
            "imu_samples": len(imu),
            "static_points": int(offsets[-1]),
            "duplicate_radar_stamps_dropped": duplicate_radar_stamps,
            "failed_velocity_frames": int(np.isnan(np.asarray(velocities)[:, 0]).sum()),
            "elapsed_s": time.time() - started,
        },
    )


def fill_velocity(velocity: np.ndarray) -> np.ndarray:
    filled = velocity.copy()
    good = np.isfinite(filled).all(axis=1)
    if good.sum() < 2:
        raise ValueError("insufficient valid Doppler velocity estimates")
    for axis in range(3):
        filled[:, axis] = np.interp(
            np.arange(len(filled)), np.flatnonzero(good), filled[good, axis]
        )
    return filled


def integrate_front_end(cache: dict, attitude_mode: str) -> dict:
    t = cache["t"]
    imu_t = cache["imu_t"]
    gyro_radar = cache["imu_gyro"] @ ARS548_R_MTI3DK.T
    velocity = fill_velocity(cache["velocity"])
    speed = np.linalg.norm(velocity, axis=1)
    moving = np.flatnonzero(speed > 0.5)
    if not len(moving):
        raise ValueError("no moving radar frames")
    stationary = imu_t < t[moving[0]]
    if stationary.sum() < 50:
        raise ValueError("insufficient stationary IMU samples")
    gyro_bias = gyro_radar[stationary].mean(axis=0)
    yaw = np.r_[
        0.0,
        np.cumsum(
            0.5
            * ((gyro_radar[:-1, 2] - gyro_bias[2]) + (gyro_radar[1:, 2] - gyro_bias[2]))
            * np.diff(imu_t)
        ),
    ]
    yaw_at_radar = np.interp(t, imu_t, yaw)
    quat = cache["imu_quat"] / np.linalg.norm(cache["imu_quat"], axis=1, keepdims=True)
    mti_world = Slerp(imu_t, Rotation.from_quat(quat))(np.clip(t, imu_t[0], imu_t[-1]))
    orientation_radar = mti_world * Rotation.from_matrix(BODY_R_MTI3DK.T @ BODY_R_ARS548)
    euler = orientation_radar.as_euler("zyx")
    if attitude_mode == "gyro":
        euler[:, 0] = yaw_at_radar
    elif attitude_mode != "orientation":
        raise ValueError(attitude_mode)
    rotations = Rotation.from_euler("zyx", euler).as_matrix()
    world_velocity = np.einsum("nij,nj->ni", rotations[:, :2, :], velocity)
    xy = trapezoid_xy(t, world_velocity)
    return {
        "t": t,
        "xy": xy,
        "velocity": velocity,
        "yaw": euler[:, 0],
        "rotation": rotations,
        "gyro_bias_rad_s": gyro_bias,
        "stationary_samples": int(stationary.sum()),
    }


def run(attitude_mode: str) -> None:
    with np.load(CACHE) as cache:
        estimate = integrate_front_end(cache, attitude_mode)
    gt_xy, valid, gt = reference_xy(estimate["t"])
    metric = horizontal_ate(estimate["xy"][valid], gt_xy[valid])
    tag = f"baseline_{attitude_mode}"
    np.savez(
        WORK / f"{tag}_trajectory.npz",
        t=estimate["t"][valid],
        estimated_xy=estimate["xy"][valid],
        reference_xy=gt_xy[valid],
        aligned_xy=metric["aligned_xy"],
        errors_m=metric["errors_m"],
        yaw=estimate["yaw"][valid],
    )
    result = {
        "sequence": SEQUENCE,
        "radar": "Continental ARS548",
        "radar_topic": "/ars548",
        "imu": "MTi3DK",
        "imu_topic": "/mti3dk/imu",
        "attitude_mode": attitude_mode,
        "radar_frames": int(valid.sum()),
        "ground_truth": str(GT.relative_to(REPO)),
        "ground_truth_start": float(gt[0, 0]),
        "ground_truth_end": float(gt[-1, 0]),
        "horizontal_path_m": float(np.linalg.norm(np.diff(gt[:, 1:3], axis=0), axis=1).sum()),
        "timestamp_rule": "radar header stamps; linear XY interpolation; no extrapolation",
        "ate_m": metric["ate_m"],
        "target_ate_m": 2.10,
        "target_met": bool(metric["ate_m"] <= 2.10),
        "mean_m": metric["mean_m"],
        "median_m": metric["median_m"],
        "p95_m": metric["p95_m"],
        "max_m": metric["max_m"],
        "final_m": metric["final_m"],
        "alignment": metric["alignment"],
        "gyro_bias_rad_s": estimate["gyro_bias_rad_s"].tolist(),
        "stationary_imu_samples": estimate["stationary_samples"],
    }
    dump_json(WORK / f"{tag}_results.json", result)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("simulate")
    subparsers.add_parser("extract")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--attitude", choices=("gyro", "orientation"), default="gyro")
    args = parser.parse_args()
    if args.command == "simulate":
        simulate()
    elif args.command == "extract":
        extract()
    else:
        run(args.attitude)


if __name__ == "__main__":
    main()
