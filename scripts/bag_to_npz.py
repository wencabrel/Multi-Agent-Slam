"""Convert a Super4DR bag's radar topic to data/super4dr_bag/<seq>/radar.npz.

Design: docs/design/dataset_loaders.md ("Super4DR self-collected bags"). The bag is
untrusted input: run with `python -I`. Checks raise, never repair.

usage: python -I scripts/bag_to_npz.py --input <seq>.bag --output data/super4dr_bag/<seq>/
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.pipeline.datasets.super4dr import (  # noqa: E402
    FIELDS,
    FLAG_CHANNELS,
    FLOAT_CHANNELS,
    FRAME_ID,
    MSGTYPE,
    NPZ_NAME,
    POINT_STEP,
    R_CANONICAL_FROM_CAR,
    TOPIC,
)

_NP = {7: "<f4", 4: "<u2"}
DTYPE = np.dtype(
    dict(
        names=[f[0] for f in FIELDS],
        formats=[_NP[f[1]] for f in FIELDS],
        offsets=[f[2] for f in FIELDS],
        itemsize=POINT_STEP,
    )
)


def _check_layout(msg, where: str) -> None:
    got = tuple((f.name, f.datatype, f.offset) for f in msg.fields)
    if got != FIELDS or any(f.count != 1 for f in msg.fields):
        raise ValueError(f"{where}: field layout {got} != expected {FIELDS}")
    if msg.point_step != POINT_STEP or msg.is_bigendian:
        raise ValueError(f"{where}: point_step {msg.point_step} / bigendian {msg.is_bigendian}")
    if msg.header.frame_id != FRAME_ID:
        raise ValueError(f"{where}: frame_id {msg.header.frame_id!r} != {FRAME_ID!r}")


def convert(bag: Path, out_dir: Path) -> dict:
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    xyz, ch, counts, stamp, bag_time = (
        [],
        {k: [] for k in (*FLOAT_CHANNELS, *FLAG_CHANNELS)},
        [],
        [],
        [],
    )
    with Reader(bag) as r:
        conns = [c for c in r.connections if c.topic == TOPIC]
        if not conns:  # rosbags treats connections=[] as "no filter"
            raise FileNotFoundError(f"{bag}: no {TOPIC} topic")
        for c in conns:
            if c.msgtype != MSGTYPE:
                raise ValueError(f"{bag}: {TOPIC} has type {c.msgtype}, expected {MSGTYPE}")
        for i, (c, t, raw) in enumerate(r.messages(connections=conns)):
            m = ts.deserialize_ros1(raw, c.msgtype)
            where = f"{bag.name} frame {i}"
            _check_layout(m, where)
            n = m.width * m.height
            if n == 0:
                raise ValueError(f"{where}: empty frame")
            a = np.frombuffer(m.data, DTYPE, count=n)
            p = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
            vals = [p] + [a[k] for k in FLOAT_CHANNELS]
            if not all(np.isfinite(v).all() for v in vals):
                raise ValueError(f"{where}: non-finite values")
            s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if stamp and not s > stamp[-1]:
                raise ValueError(f"{where}: header stamp {s:.6f} not after {stamp[-1]:.6f}")
            xyz.append((p @ R_CANONICAL_FROM_CAR.T).astype(np.float32))
            for k in ch:
                ch[k].append(a[k].copy())
            counts.append(n)
            stamp.append(s)
            bag_time.append(t * 1e-9)
    if not counts:
        raise ValueError(f"{bag}: no radar frames")
    try:
        sha = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        sha = "unknown"
    meta = dict(
        source_bag=bag.name,
        source_bytes=bag.stat().st_size,
        topic=TOPIC,
        frame_id=FRAME_ID,
        R_canonical_from_car=R_CANONICAL_FROM_CAR.tolist(),
        converter_git=sha,
    )
    st = np.array(stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (NPZ_NAME + ".tmp.npz")
    np.savez(
        tmp,
        xyz=np.concatenate(xyz),
        **{k: np.concatenate(v) for k, v in ch.items()},
        offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        stamp=st,
        bag_time=np.array(bag_time),
        meta=np.array(json.dumps(meta)),
    )
    tmp.replace(out_dir / NPZ_NAME)
    dts = np.diff(st)
    return dict(
        bag=bag.name,
        frames=len(counts),
        points=int(sum(counts)),
        pts_per_frame_p5_p50_p95=np.percentile(counts, [5, 50, 95]).tolist(),
        dt_median=float(np.median(dts)) if len(dts) else None,
        dt_max=float(dts.max()) if len(dts) else None,
        duration_s=float(st[-1] - st[0]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(convert(args.input, args.output)))


if __name__ == "__main__":
    main()
