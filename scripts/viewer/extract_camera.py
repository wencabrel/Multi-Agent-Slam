"""Extract the colour and infrared camera streams of a Super4DR bag for the 3D viewer.

Every frame is decoded, shrunk to a small JPEG and appended to one binary file per camera; an index (stamp relative to the session's first radar frame, byte offset, byte length)
lets the viewer fetch any frame with an HTTP range request.  The cameras are only shown to the viewer: no method reads them.

usage: python -I scripts/viewer/extract_camera.py --bag data/super4dr_bag/canteen/canteen.bag --radar data/super4dr_bag/canteen/radar.npz --out outputs/viewer/canteen/session_day --fps 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TOPICS = {"color": "/camera/color/image_raw/compressed", "ir": "/iray/image_raw/compressed"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bag",
        type=Path,
        nargs="+",
        required=True,
        help="one or several bags of the session, in time order",
    )
    ap.add_argument("--topic-color", default=TOPICS["color"])
    ap.add_argument(
        "--topic-ir", default=TOPICS["ir"], help="thermal / infrared stream; empty to skip"
    )
    ap.add_argument(
        "--radar",
        type=Path,
        required=True,
        help="radar.npz of the same session (its first stamp is the session clock zero)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--quality", type=int, default=70)
    a = ap.parse_args()
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    t0 = float(np.load(a.radar)["stamp"][0])
    a.out.mkdir(parents=True, exist_ok=True)
    topics = {"color": a.topic_color, **({"ir": a.topic_ir} if a.topic_ir else {})}
    files = {k: open(a.out / f"cam_{k}.bin", "wb") for k in topics}
    index = {k: {"t": [], "off": [], "len": []} for k in topics}
    last = {k: -1e9 for k in topics}
    pos = {k: 0 for k in topics}
    kind = {v: k for k, v in topics.items()}

    def stream():
        for bag in a.bag:
            with Reader(bag) as r:
                conns = [c for c in r.connections if c.topic in kind]
                yield from r.messages(connections=conns)

    for c, _, raw in stream():
        k = kind[c.topic]
        m = ts.deserialize_ros1(raw, c.msgtype)
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 - t0
        if s - last[k] < 1.0 / a.fps - 1e-6:
            continue
        img = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h = int(round(img.shape[0] * a.width / img.shape[1]))
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.resize(img, (a.width, h), interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, a.quality],
        )
        if not ok:
            continue
        b = buf.tobytes()
        files[k].write(b)
        index[k]["t"].append(round(s, 4))
        index[k]["off"].append(pos[k])
        index[k]["len"].append(len(b))
        pos[k] += len(b)
        last[k] = s
        if len(index[k]["t"]) % 200 == 0:
            print(k, len(index[k]["t"]), round(s, 1), flush=True)
    for f in files.values():
        f.close()
    (a.out / "cam_index.json").write_text(
        json.dumps({"fps": a.fps, "width": a.width, "streams": index})
    )
    print(
        json.dumps(
            {
                k: {
                    "frames": len(v["t"]),
                    "bytes": pos[k],
                    "first_s": v["t"][:1],
                    "last_s": v["t"][-1:],
                }
                for k, v in index.items()
            }
        )
    )


if __name__ == "__main__":
    main()
