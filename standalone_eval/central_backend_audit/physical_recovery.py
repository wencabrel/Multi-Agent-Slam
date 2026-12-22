from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

from backend import optimise_physical
from core.consensus.heading_field import integrate, session_increments
from core.consensus.riemannian_admm import Edge

WORK = Path(__file__).resolve().parent
REPO = WORK.parents[1]
NAMES = ("R", "S", "D")
SEQUENCES = {"R": "20240113/data2", "S": "20240113/data3", "D": "20231201/data2"}


def truth_path(straight=False, n=240):
    t = np.arange(n) * 0.1
    yaw_rate = np.zeros(n) if straight else 0.16 * np.sin(t / 5.0) + 0.04 * np.cos(t / 2.0)
    yaw = np.r_[0.0, np.cumsum(0.5 * (yaw_rate[:-1] + yaw_rate[1:]) * np.diff(t))]
    speed = np.full(n, 0.4) if straight else 0.45 + 0.08 * np.sin(t / 4.0)
    step = 0.5 * (speed[:-1] + speed[1:]) * 0.1
    xy = np.zeros((n, 2))
    xy[1:] = np.cumsum(np.column_stack([step * np.cos(yaw[:-1]), step * np.sin(yaw[:-1])]), axis=0)
    return np.column_stack([xy, yaw]), t


def corrupt(truth, times, bias, scale, spacing=80):
    increments = session_increments(truth, times)
    knots = np.unique(np.r_[np.arange(0, len(truth), spacing), len(truth) - 1])
    return integrate(
        *increments[:3],
        increments[3],
        increments[4],
        knots,
        -np.asarray(bias),
        (0.0, 0.0, 0.0),
        s_knots=np.asarray(scale),
    )


def jacobian_rank(jacobian):
    norms = np.linalg.norm(jacobian, axis=0)
    scaled = jacobian[:, norms > 1e-12] / norms[norms > 1e-12]
    singular = np.linalg.svd(scaled, compute_uv=False)
    tolerance = max(jacobian.shape) * np.finfo(float).eps * singular[0]
    return {
        "singular_values": singular.tolist(),
        "rank": int((singular > tolerance).sum()),
        "columns": int(jacobian.shape[1]),
        "nullity": int(jacobian.shape[1] - (singular > tolerance).sum()),
        "practical_rank_1e-3": int((singular > 1e-3).sum()),
        "practical_rank_1e-4": int((singular > 1e-4).sum()),
        "practical_nullity_1e-4": int((singular <= 1e-4).sum()),
        "condition_number": float(singular[0] / max(singular[-1], 1e-30)),
    }


def synthetic_case(name, common_mode=False, straight=False, prior=False):
    truth, times = truth_path(straight=straight)
    planted = [
        np.array([0.0008, 0.0005, -0.0002, -0.0006]),
        np.array([-0.0004, 0.0002, 0.0007, 0.0003]),
    ]
    scales = [np.array([0.01, -0.015, 0.02, 0.005]), np.array([-0.02, 0.01, 0.015, -0.005])]
    if common_mode:
        planted[1] = planted[0].copy()
        scales[1] = scales[0].copy()
    bad = [corrupt(truth, times, planted[s], scales[s]) for s in range(2)]
    rng = np.random.default_rng(4)
    edges = []
    for k in range(0, len(truth), 4):
        z = np.array([0.0, 0.0, 0.0])
        z[:2] = rng.normal(0.0, 0.02, 2)
        z[2] = rng.normal(0.0, np.radians(0.03))
        edges.append(Edge(0, k, 1, k, z, 0.05, np.radians(0.1)))
    corrected, info = optimise_physical(
        bad,
        edges,
        80,
        [times, times],
        physical_prior=prior,
        loss="quadratic",
        return_linearization=True,
    )
    _, _, jacobian = info.pop("linearization")
    estimated_bias = [np.asarray(values) for values in info["bias_rad_s"]]
    estimated_scale = [np.asarray(values) for values in info["scale_delta"]]
    return {
        "case": name,
        "physical_prior": prior,
        "common_mode": common_mode,
        "straight": straight,
        "planted_bias_rad_s": [values.tolist() for values in planted],
        "estimated_bias_rad_s": info["bias_rad_s"],
        "bias_rmse_rad_s": float(np.sqrt(np.mean([(estimated_bias[s] + planted[s]) ** 2 for s in range(2)]))),
        "planted_scale": [values.tolist() for values in scales],
        "estimated_scale": info["scale_delta"],
        "scale_rmse": float(np.sqrt(np.mean([(estimated_scale[s] + scales[s]) ** 2 for s in range(2)]))),
        "relative_bias_rmse_rad_s": float(
            np.sqrt(
                np.mean(
                    (
                        (estimated_bias[0] - estimated_bias[1])
                        - (planted[0] - planted[1])
                    )
                    ** 2
                )
            )
        ),
        "relative_scale_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        (estimated_scale[0] - estimated_scale[1])
                        + (scales[0] - scales[1])
                    )
                    ** 2
                )
            )
        ),
        "final_position_rmse_m": float(np.sqrt(np.mean([(corrected[s][:, :2] - truth[:, :2]) ** 2 for s in range(2)]))),
        "observability": jacobian_rank(jacobian),
        "solver_success": info["success"],
        "relative_optimality": info["relative_optimality"],
    }


def extract_real_imu():
    config = yaml.safe_load((REPO / "experiments/configs/aspect_test.yaml").read_text())
    sensor = config["sensors"]["oculii"]
    body_r_xt = np.asarray(config["body_R_xt32"], float)
    body_r_x36 = body_r_xt @ np.asarray(config["x36d_R_xt32"], float).T
    body_r_oculii = body_r_x36 @ np.asarray(sensor["x36d_R_sensor"]["default"], float)
    radar_r_imu = body_r_oculii.T @ body_r_x36
    typestore = get_typestore(Stores.ROS1_NOETIC)
    output = {}
    for name in NAMES:
        odometry = np.load(REPO / f"outputs/p5_snail/odometry/odom_snail_{name}_oculii.npz")
        speed = np.linalg.norm(np.nan_to_num(odometry["v_radar"]), axis=1)
        moving = np.flatnonzero(speed > 0.2)
        move_time = odometry["t"][moving[0]]
        rows = []
        bag = REPO / f"data/snail_radar/{SEQUENCES[name]}.bag"
        with Reader(bag) as reader:
            connections = [c for c in reader.connections if c.topic == "/x36d/imu_raw"]
            for connection, _, raw in reader.messages(connections=connections):
                message = typestore.deserialize_ros1(raw, connection.msgtype)
                stamp = message.header.stamp
                timestamp = stamp.sec + stamp.nanosec * 1e-9
                if timestamp >= move_time:
                    break
                w = message.angular_velocity
                rows.append([timestamp, w.x, w.y, w.z])
        imu = np.asarray(rows)
        gyro = imu[:, 1:4] @ radar_r_imu.T
        output[name] = {
            "stationary_samples": len(imu),
            "stationary_seconds": float(imu[-1, 0] - imu[0, 0]),
            "gyro_bias_rad_s": gyro.mean(axis=0).tolist(),
            "gyro_bias_std_rad_s": gyro.std(axis=0).tolist(),
        }
        print(name, output[name], flush=True)
    (WORK / "real_imu_measurements.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


def real_comparison(imu):
    incumbent = json.loads((WORK / "incumbent_reproduction.json").read_text())
    output = {}
    for index, name in enumerate(NAMES):
        session = np.load(WORK / f"inputs/snail/snail_{name}.npz")
        odometry_path = np.linalg.norm(np.diff(session["p"][:, :2], axis=0), axis=1).sum()
        reference_path = np.linalg.norm(np.diff(session["ref_xy"], axis=0), axis=1).sum()
        measured_scale = reference_path / odometry_path - 1.0
        backend_bias = np.asarray(incumbent["bias_rad_s"][index])
        backend_scale = np.asarray(incumbent["scale_delta"][index])
        output[name] = {
            "front_end_removed_stationary_gyro_z_bias_rad_s": imu[name]["gyro_bias_rad_s"][2],
            "independent_stationary_gyro_z_bias_rad_s": imu[name]["gyro_bias_rad_s"][2],
            "backend_bias_is_residual_after_front_end_calibration": True,
            "backend_bias_mean_rad_s": float(backend_bias.mean()),
            "backend_bias_median_rad_s": float(np.median(backend_bias)),
            "independent_path_scale_delta": float(measured_scale),
            "backend_scale_mean": float(backend_scale.mean()),
            "backend_scale_median": float(np.median(backend_scale)),
        }
    output["pairwise_scale"] = {}
    for first, second in (("R", "S"), ("R", "D"), ("S", "D")):
        output["pairwise_scale"][f"{first}-{second}"] = {
            "independent_difference": output[first]["independent_path_scale_delta"]
            - output[second]["independent_path_scale_delta"],
            "backend_difference": output[first]["backend_scale_mean"]
            - output[second]["backend_scale_mean"],
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-real", action="store_true")
    args = parser.parse_args()
    cases = [
        synthetic_case("independent_drift_with_priors", prior=True),
        synthetic_case("independent_drift_without_priors", prior=False),
        synthetic_case("common_mode_relative_edges", common_mode=True, prior=False),
        synthetic_case("straight_route", straight=True, prior=False),
    ]
    imu = extract_real_imu() if args.extract_real else json.loads((WORK / "real_imu_measurements.json").read_text())
    result = {
        "synthetic": cases,
        "real_independent_measurements": real_comparison(imu),
        "interpretation": "Rank and parameter errors are reported separately; a prior can regularize an unobservable common mode without making it independently identifiable.",
    }
    (WORK / "physical_recovery_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
