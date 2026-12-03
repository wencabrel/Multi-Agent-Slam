"""Phase 4: per-frame runtime of the Phase 2 odometry, stage by stage (GUIDELINE Phase 4 check: < 20 ms/frame odometry on the target GPU; the paper reports 15.9 ms on a 4090).

Stages measured with GPU synchronisation, batch size 1 (one frame / pair at a time, as an online system would run):
  * Doppler ego-velocity of every frame (core/radar/doppler.ego_velocity)                      -- both modes
  * attitude: integrate_mahony over the IMU samples between scans (whole sequence / number of frames) -- both modes (CPU, numpy)
  * EM-ICP yaw of consecutive pairs (experiments/front_end/rio._em_icp)                         -- handheld mode only (median speed < 3 m/s)
Frame preprocessing (point-cloud cropping / sampling to the 256-point cache) is not included; it ran once offline for the cache and is reported separately by the cache script.

usage: PYTHONPATH=. python experiments/phase4/time_odometry.py --repo . --seq loop2 cp --n 300
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_front_end as RF  # noqa: E402

from core.radar.attitude import GATE_DEFAULT, KP_DEFAULT, integrate_mahony  # noqa: E402
from core.radar.doppler import ego_velocity  # noqa: E402

_s = importlib.util.spec_from_file_location("rio", HERE.parent / "front_end/rio.py")
rio = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rio)


def sync():
    torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--seq", nargs="+", default=["loop2", "cp"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("outputs/phase4"))
    a = ap.parse_args()
    repo = a.repo.resolve()
    res = []
    for seq in a.seq:
        cache = RF.load_cache(repo, seq)
        odom = np.load(repo / f"outputs/p5_snail/odometry/odom_ntu_{seq}_oculii.npz")
        imu = np.load(repo / f"outputs/front_end/imu/ntu_{seq}.npz")
        speed = np.linalg.norm(np.nan_to_num(odom["v_radar"]), axis=1)
        mode = "handheld" if float(np.median(speed)) < rio.HANDHELD_SPEED_THRESH else "vehicle"
        N = len(cache["t"]) - 1
        ks = np.linspace(10, N - 10, a.n).astype(int)
        # warm-up (CUDA init, kernel compilation)
        for k in ks[:20]:
            f = RF.frames(cache, np.array([k]), "cuda")
            ego_velocity(f.points, ~f.is_duplicate)
        sync()
        t_ego = []
        for k in ks:
            f = RF.frames(cache, np.array([k]), "cuda")
            sync()
            t0 = time.perf_counter()
            ego_velocity(f.points, ~f.is_duplicate)
            sync()
            t_ego.append((time.perf_counter() - t0) * 1e3)
        t_icp = []
        if mode == "handheld":
            for k in ks[:20]:
                s_, tg = RF.frames(cache, np.array([k]), "cuda"), RF.frames(cache, np.array([k + 1]), "cuda")
                rio._em_icp(s_.points[..., :3], tg.points[..., :3], ~s_.is_duplicate, ~tg.is_duplicate)
            sync()
            for k in ks:
                s_, tg = RF.frames(cache, np.array([k]), "cuda"), RF.frames(cache, np.array([k + 1]), "cuda")
                sync()
                t0 = time.perf_counter()
                rio._em_icp(s_.points[..., :3], tg.points[..., :3], ~s_.is_duplicate, ~tg.is_duplicate)
                sync()
                t_icp.append((time.perf_counter() - t0) * 1e3)
        it, gyro, acc = imu["t"], imu["gyro"], imu["acc"]
        t0 = time.perf_counter()
        integrate_mahony(it, gyro, acc, bias=gyro[:200].mean(0), kp=KP_DEFAULT if mode == "vehicle" else 0.0, gate=GATE_DEFAULT, speed=np.interp(it, odom["t"], speed) if mode == "vehicle" else None, g0=acc[:200].mean(0))
        att_ms = (time.perf_counter() - t0) * 1e3 / len(odom["t"])
        r = dict(seq=seq, mode=mode, frames_timed=int(len(ks)), ego_velocity_ms_mean=float(np.mean(t_ego)), ego_velocity_ms_p95=float(np.percentile(t_ego, 95)), attitude_ms_per_frame=att_ms,
                 em_icp_ms_mean=float(np.mean(t_icp)) if t_icp else 0.0, em_icp_ms_p95=float(np.percentile(t_icp, 95)) if t_icp else 0.0)
        r["total_ms_mean"] = r["ego_velocity_ms_mean"] + r["attitude_ms_per_frame"] + r["em_icp_ms_mean"]
        r["total_ms_p95_est"] = r["ego_velocity_ms_p95"] + r["attitude_ms_per_frame"] + r["em_icp_ms_p95"]
        res.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "runtime.json").write_text(json.dumps(res, indent=1))
    print(f"GPU: {torch.cuda.get_device_name(0)} | guideline check: < 20 ms/frame; paper 15.9 ms (4090)")


if __name__ == "__main__":
    main()
