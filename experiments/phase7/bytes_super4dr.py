"""Phase 7: bytes per second per session of the Super4DR pipeline, from really packed messages (core.comm.payload; accounting of experiments/phase6/payload_bytes_eval.py).

Per pair (day/night, field-of-view agents) the full pipeline is run (vote association, killer_demo.fuse_pair) and the messages it implies are packed:
  ONLINE         every keyframe (every 10 m of odometry) a session broadcasts its odometry pose + ring descriptor + M positions (pack_broadcast); every supporting edge of the vote costs one EDGE message (pack_edge).
                 The receiver verifies its shortlist LOCALLY: the vote adds no bytes beyond those messages.  KB/s per session in windows of 10 s of its own time: median / p95 / max (the guideline budget is 10 KB/s median).
  CONSOLIDATION  the edge audit (every session sends its keyframe poses once) and ITERS iterations of the decentralised ADMM in which each session sends the separator poses of its edges.  The Phase 7 pipeline solves the
                 drift field centrally; this number is what the decentralised solver of Phase 6 would cost on these edges (ITERS = 185 as in Phase 6), reported separately and clearly labelled.
No reference is read.

usage (torch env, repo root): PYTHONPATH=. python experiments/phase7/bytes_super4dr.py --cache-dn <dir with gyro-bias caches> --cache-fov-library <dir> --cache-fov-canteen <dir> [--out outputs/phase7/bytes_super4dr.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


kd = _load(REPO / "experiments/phase65/killer_demo.py", "killer_demo")
pb = _load(REPO / "experiments/phase6/payload_bytes_eval.py", "payload_bytes_eval")


def measure(name: str, cache: Path, a: str, b: str, M: int, iters: int) -> dict:
    SA, SB, Pb, Pf, info = kd.fuse_pair(cache, a, b, accept="multihyp")
    sess = {0: SA, 1: SB}
    edges = [(o, no, t, nt, np.zeros(3), sess[t]["t"][nt]) for o, no, t, nt in info.get("edge_list", [])]
    rep = pb.account(name, sess, edges, iters, M)
    rep["fused"] = "verdict" not in info
    rep["supporting_edges"] = len(edges)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dn", type=Path, required=True)
    ap.add_argument("--cache-fov-library", type=Path, required=True)
    ap.add_argument("--cache-fov-canteen", type=Path, required=True)
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--iters", type=int, default=185)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/phase7/bytes_super4dr.json")
    a = ap.parse_args()
    jobs = [("library day/night", a.cache_dn, "library", "library_night"), ("canteen day/night", a.cache_dn, "canteen", "canteen_night"),
            ("FOV library", a.cache_fov_library, "library_A", "library_B"), ("FOV canteen", a.cache_fov_canteen, "canteen_A", "canteen_B")]
    out = {}
    for name, cache, x, y in jobs:
        out[name] = measure(name, cache, x, y, a.M, a.iters)
        for sid, v in out[name]["sessions"].items():
            print(f"{name:20s} session {sid}: {v['keyframes']} keyframes, {v['duration_s']:.0f} s | broadcast {v['bytes_per_keyframe_broadcast']} B/keyframe | online KB/s median {v['online_KB_per_s']['median']} p95 {v['online_KB_per_s']['p95']} max {v['online_KB_per_s']['max']} | "
                  f"edge messages {v['edge_messages']} | consolidation {v['consolidation_MB']} MB ({v['consolidation_avg_KB_per_s_if_spread']} KB/s if spread) | total avg {v['total_avg_KB_per_s']} KB/s", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    main()
