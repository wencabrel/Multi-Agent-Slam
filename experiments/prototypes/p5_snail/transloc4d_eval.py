"""Baseline B5: TransLoc4D (CVPR 2024), learned + supervised, official SNAIL weights.

Design: docs/design/p5_snail_prototype.md, caveat-closure protocol (ADR 0010).
Runs in the `transloc4d` env with the read-only clone extracted/upstream/transloc4d @413e497.
Everything that touches the model is THEIR code, with THEIR SNAIL settings:
  scan = Oculii /radar_enhanced_pcl2 [x, y, z, Doppler, Power] (their eagleg7/enhanced source)
  transloc4d.datasets.estimate_ego_vel(scan, maximum_range=250)   (2_preprocess_data.py default)
  xyz /= 250 (normalize_range), resample to 4096 points (pcs_preprocess.py defaults)
  ValSetTransform(1, mean=[0, 0], std=[1, 10])                    (config/train/snail.txt)
  quantizer + model from config/model/transloc4d.txt; test_collate_fn("RVI"); L2 retrieval
Scans: one per keyframe every 3 m of path (the Hilger variant spacing); keyframe choice and the
ground-truth file use the oracle trajectory, as all stage-1 code does. The model sees scans only.
NTU is not run: TransLoc4D's NTU4DPR data are distributed preprocessed, so its raw-scan
normalisation for NTU is not in the repository (would have to be guessed).

usage: python -I .../transloc4d_eval.py --repo . --weights data/snail_radar/transloc4d_snail.pth
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SESSIONS = {"R": "20240113/data2", "S": "20240113/data3", "D": "20231201/data2"}
PAIRS = (("S", "D"), ("R", "S"), ("R", "D"))
SPACING_M, MAX_RANGE, TARGET_PTS, SEED = 3.0, 250.0, 4096, 0


def keyframe_times(cache: Path):
    z = np.load(cache, allow_pickle=False)
    p, t = z["p"], z["t"]
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    kf = np.unique(np.searchsorted(path, np.arange(0.0, path[-1] + 1e-9, SPACING_M)))
    return t[kf], z["gt_xy"][kf], z["gt_heading"][kf]


def read_scans(bag: Path, times: np.ndarray):
    """Raw [x, y, z, Doppler, Power] of the frames whose header stamps equal `times`."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    want = {round(float(x), 6): i for i, x in enumerate(times)}
    out = [None] * len(times)
    with Reader(bag) as r:
        conns = [c for c in r.connections if c.topic == "/radar_enhanced_pcl2"]
        for c, _, raw in r.messages(connections=conns):
            m = ts.deserialize_ros1(raw, c.msgtype)
            key = round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 6)
            if key not in want:
                continue
            f = {x.name: x.offset for x in m.fields}
            n = m.width * m.height
            dt = np.dtype(
                dict(
                    names=["x", "y", "z", "d", "p"],
                    formats=["<f4"] * 5,
                    offsets=[f["x"], f["y"], f["z"], f["Doppler"], f["Power"]],
                    itemsize=m.point_step,
                )
            )
            a = np.frombuffer(m.data, dt, count=n)
            out[want[key]] = np.stack([a["x"], a["y"], a["z"], a["d"], a["p"]], 1).astype(
                np.float32
            )
    missing = sum(o is None for o in out)
    if missing:
        raise ValueError(f"{bag}: {missing} keyframe stamps not found among radar headers")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    tl = repo / "extracted/upstream/transloc4d"
    sys.path.insert(0, str(tl))
    import torch
    from transloc4d.datasets import ValSetTransform, estimate_ego_vel
    from transloc4d.datasets.test_datasets import test_collate_fn
    from transloc4d.misc import TrainingParams
    from transloc4d.models import get_model

    np.random.seed(SEED)  # estimate_ego_vel's RANSAC and resampling use np.random
    # Their config/train/snail.txt with ONLY dataset_folder changed (TrainingParams asserts the
    # training-data folder exists; it is not used for inference). Diff checked on 2026-11-25.
    train_cfg = repo / "outputs/p5_snail/variants/transloc4d/snail_eval.txt"
    params = TrainingParams(str(train_cfg), str(tl / "config/model/transloc4d.txt"))
    model = get_model(params, "cuda", str(repo / a.weights)).eval()
    tf = ValSetTransform(1, mean=params.norm_mean, std=params.norm_std)

    class _DS:  # test_collate_fn only needs `set_transform`
        set_transform = None

    collate = test_collate_fn(
        _DS(),
        params.model_params.quantizer,
        params.batch_split_size,
        params.model_params.input_representation,
    )
    vdir = repo / "outputs/p5_snail/variants/transloc4d"
    emb, report = {}, {
        "weights": str(a.weights),
        "norm_mean": params.norm_mean,
        "norm_std": params.norm_std,
    }
    for role, seq in SESSIONS.items():
        name = f"snail_{role}_oculii"
        times, gxy, ghead = keyframe_times(repo / f"outputs/p5_snail/cache/{name}.npz")
        scans = read_scans(repo / "data/snail_radar" / f"{seq}.bag", times)
        clouds, dropped = [], 0
        for s in scans:
            ok, _, proc = estimate_ego_vel(s, maximum_range=MAX_RANGE)
            if not ok or len(proc) < 3:
                dropped += 1
                proc = s[:1].copy() * 0  # placeholder keeps index alignment; reported below
            proc[:, :3] = proc[:, :3] / MAX_RANGE
            idx = np.random.choice(len(proc), TARGET_PTS, replace=len(proc) < TARGET_PTS)
            clouds.append(tf(torch.tensor(proc[idx], dtype=torch.float32)))
        vecs = []
        with torch.no_grad():
            for i in range(0, len(clouds), 64):
                batch = collate([(c, j) for j, c in enumerate(clouds[i : i + 64])])
                batch = batch if isinstance(batch, list) else [batch]
                vecs.append(
                    torch.cat(
                        [model({k: v.to("cuda") for k, v in mb.items()})["global"] for mb in batch]
                    ).cpu()
                )
        emb[name] = torch.cat(vecs).numpy()
        d = vdir / name
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "keyframes_gt.npz", xy=gxy, yaw=ghead)
        np.savez(d / "embeddings.npz", emb=emb[name], t=times)
        report[name] = dict(keyframes=len(times), ego_vel_failed=dropped)
        print(json.dumps({name: report[name]}), flush=True)
    for q, dbr in PAIRS:
        qn, dn = f"snail_{q}_oculii", f"snail_{dbr}_oculii"
        D = np.linalg.norm(emb[qn][:, None] - emb[dn][None], axis=-1).astype(
            np.float32
        )  # L2, as faiss IndexFlatL2
        np.savez_compressed(vdir / f"dist_{qn}__{dn}.npz", TransLoc4D=D)
    (vdir / "transloc4d_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
