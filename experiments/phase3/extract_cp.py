"""Phase 3 data: NTU4DRadLM cp -> radar frames (npz) + RGB images (every STEP-th, JPEG) with timestamps.

usage: python experiments/phase3/extract_cp.py --repo . --out outputs/phase3/cp [--step 6]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from core.pipeline.datasets.ntu4dradlm import NTU4DRadLMLoader, _rosbags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=6)
    a = ap.parse_args()
    root = (a.repo / "data/ntu4dradlm").resolve()
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    pts, off, t = [], [0], []
    for f in NTU4DRadLMLoader(root, "cp"):
        pts.append(f.points)
        off.append(off[-1] + len(f.points))
        t.append(f.timestamp)
    np.savez(a.out / "radar.npz", pts=np.concatenate(pts).astype(np.float32), off=np.array(off), t=np.array(t))
    print("radar frames", len(t), "points", off[-1], flush=True)
    reader_cls, ts = _rosbags()
    it = []
    k = 0
    for b in sorted((root / "cp").glob("*.bag")):
        with reader_cls(b) as r:
            conns = [c for c in r.connections if c.topic == "/rgb_cam/image_raw/compressed"]
            for c, _, raw in r.messages(connections=conns):
                if k % a.step == 0:
                    msg = ts.deserialize_ros1(raw, c.msgtype)
                    (a.out / "img" / f"{len(it):05d}.jpg").write_bytes(bytes(msg.data))
                    it.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
                k += 1
    np.save(a.out / "img_t.npy", np.array(it))
    print("images", len(it), "of", k, flush=True)


if __name__ == "__main__":
    main()
