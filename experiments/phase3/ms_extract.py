"""Phase 3 multi-session: the test region (all three NTU loop sessions pass in the same direction) and its camera images.

Region: radar frames, in the FUSED frame, within RADIUS m of CENTRE with a heading within TOL degrees of the heading of the reference pass at CENTRE; the contiguous runs (>= MIN_RUN frames) of
each session.  Camera images (every STEP-th, JPEG) of the time windows of those runs are extracted from the bags (no other images are read).

usage: python experiments/phase3/ms_extract.py --repo . --poses outputs/phase3/ms/poses.npz --out outputs/phase3/ms
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ms_common as mc  # noqa: E402

CENTRE, RADIUS, TOL_DEG, MIN_RUN, STEP = (-54.0, 5.0), 100.0, 60.0, 40, 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--poses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    Z = np.load(a.poses)
    caches = {n: mc.load_cache(repo, n) for n in mc.NAMES}
    fp = {n: mc.frame_poses(caches[n], Z[f"t_{n}"], Z[f"P0_{n}"], Z[f"F_{n}"], Z[f"C_{n}"]) for n in mc.NAMES}
    # reference heading at the centre: loop2 frame closest to the centre
    R2, p2 = fp["loop2"]
    i0 = int(np.argmin(np.linalg.norm(p2[:, :2] - np.array(CENTRE), axis=1)))
    h0 = np.arctan2(R2[i0, 1, 0], R2[i0, 0, 0])
    region = {"centre": CENTRE, "radius": RADIUS, "tol_deg": TOL_DEG, "step": STEP, "sessions": {}}
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    for n in mc.NAMES:
        R, p = fp[n]
        h = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        m = (np.linalg.norm(p[:, :2] - np.array(CENTRE), axis=1) < RADIUS) & (np.abs(np.angle(np.exp(1j * (h - h0)))) < np.radians(TOL_DEG))
        idx = np.nonzero(m)[0]
        runs = np.split(idx, np.nonzero(np.diff(idx) > 5)[0] + 1)
        runs = [r for r in runs if len(r) >= MIN_RUN]
        t = caches[n]["t"]
        wins = [(float(t[r[0]]), float(t[r[-1]])) for r in runs]
        print(f"{n}: {int(m.sum())} frames in region, {len(runs)} runs {[len(r) for r in runs]}, windows {[round(w[1] - w[0], 1) for w in wins]} s", flush=True)
        (a.out / n / "img").mkdir(parents=True, exist_ok=True)
        times, k = [], 0
        for bag in sorted((repo / "data/ntu4dradlm" / n).glob("*.bag"), key=lambda q: int(q.stem.rsplit("_", 1)[1])):
            with Reader(bag) as r:
                conns = [c for c in r.connections if c.topic == "/rgb_cam/image_raw/compressed"]
                for lo, hi in wins:
                    if hi < r.start_time * 1e-9 or lo > r.end_time * 1e-9:
                        continue
                    for c, tn, raw in r.messages(connections=conns, start=int(lo * 1e9), stop=int(hi * 1e9)):
                        if k % STEP == 0:
                            msg = ts.deserialize_ros1(raw, c.msgtype)
                            (a.out / n / "img" / f"{len(times):05d}.jpg").write_bytes(bytes(msg.data))
                            times.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
                        k += 1
        np.save(a.out / n / "img_t.npy", np.array(times))
        region["sessions"][n] = {"frames": idx.tolist(), "windows": wins, "images": len(times)}
        print(f"   images extracted: {len(times)} (of {k} in the windows)", flush=True)
    (a.out / "region.json").write_text(json.dumps(region))


if __name__ == "__main__":
    main()
