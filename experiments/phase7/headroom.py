"""Phase 7: how much can the fusion still gain?  For every pair, the per-session map F-score at 1 m (union region) of

  placement                    the rigid placement of the vote
  fused (pipeline edges)       the final pipeline
  perfect edges, same pairs    the SAME fusion (placement, odometry, solver, local drift field) fed with the pipeline's keyframe pairs but the TRUE relative pose (built from the reference)
  perfect edges, dense         one true edge per keyframe of each session (nearest keyframe of the other session within 10 m)
  oracle                       the radar map with the reference poses

Reading: if the perfect edges do not reach the oracle, relative inter-session edges cannot close the gap (the error left is each session's own odometry drift, invisible to edges between sessions), whatever
the association does.  Measured 2026-12-04: they do not (library day 0.593 / 0.594 vs oracle 0.652).  The reference only builds the bounds and scores.

usage (torch env, repo root): PYTHONPATH=. python experiments/phase7/headroom.py --cache-dn <gyro-bias caches> --cache-fov-library <dir> --cache-fov-canteen <dir> [--out outputs/phase7/headroom.json]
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
sp = kd.sp
from core.consensus.central_field import optimise_fields  # noqa: E402
from core.consensus.riemannian_admm import Edge  # noqa: E402
from core.consensus.trajectory_pgo import compose, inverse, relative  # noqa: E402

JOBS = {"library day/night": ("dn", "library", "library_night", "library", "library_night", False, "outputs/phase65_persession_local/library_dn"),
        "canteen day/night": ("dn", "canteen", "canteen_night", "canteen", "canteen_night", False, "outputs/phase65_persession_local/canteen_dn"),
        "FOV library": ("fovl", "library_A", "library_B", "library", "library", True, "outputs/phase65_persession_local/fov_library"),
        "FOV canteen": ("fovc", "canteen_A", "canteen_B", "canteen", "canteen", True, "outputs/phase65_persession_local/fov_canteen")}


def measure(cache: Path, a: str, b: str, seq_a: str, seq_b: str, same: bool, maps_dir: Path) -> dict:
    Z = np.load(next(maps_dir.glob("killer_demo_*_maps.npz")))
    ref, cu, co = Z["ref"], Z["cover_union"], Z["cover_overlap"]
    SA, SB, Pb, Pf, info = kd.fuse_pair(cache, a, b, accept="multihyp")
    to_day = None if same else kd.night_to_day_per_scan(REPO, b)[0]
    kref = {0: kd.ref_pose_at(REPO, seq_a, SA["t"]), 1: kd.ref_pose_at(REPO, seq_b, SB["t"], to_day)}
    fA, fB = kd.ref_pose_at(REPO, seq_a, SA["frames"]["t"]), kd.ref_pose_at(REPO, seq_b, SB["frames"]["t"], to_day)
    P0 = [SA["pose"].copy(), SB["pose"].copy()]
    odo = [[(k, k + 1, relative(p[k], p[k + 1]), *sp.ODO) for k in range(len(p) - 1)] for p in P0]
    same_pairs = [tuple(e) for e in info["edge_list"]]
    d = np.linalg.norm(kref[0][:, None, :2] - kref[1][None, :, :2], axis=2)
    dense = sorted({(1, int(j), 0, int(i)) for i, j in enumerate(d.argmin(1)) if d[i, j] < 10.0} | {(1, int(j), 0, int(d[:, j].argmin())) for j in range(d.shape[1]) if d[:, j].min() < 10.0})

    def fuse_with(pairs):
        return optimise_fields(Pb, odo, [Edge(o, no, t, nt, relative(kref[o][no], kref[t][nt]), *sp.INTER) for o, no, t, nt in pairs], sp.KNOT, local_field=True)

    def oracle(S, r):
        fr = S["frames"]
        G = np.stack([compose(r[f], inverse(np.array([fr["p"][f][0], fr["p"][f][1], np.arctan2(fr["R"][f][1, 0], fr["R"][f][0, 0])]))) for f in range(len(fr["R"]))])
        return kd.radar_world(S, G)[0]

    variants = {"placement": Pb, "fused (pipeline edges)": Pf, f"perfect edges, same {len(same_pairs)} pairs": fuse_with(same_pairs), f"perfect edges, dense {len(dense)} pairs": fuse_with(dense)}
    out = {}
    for name, P in variants.items():
        wa, pa = kd.radar_world(SA, kd.frame_transforms(SA, P[0]))
        wb, pb = kd.radar_world(SB, kd.frame_transforms(SB, P[1]))
        R, t = kd.umeyama2d(np.concatenate([pa, pb]), np.concatenate([fA[:, :2], fB[:, :2]]))
        out[name] = {s: {reg: kd.fscore(kd.voxels(kd.apply(R, t, w)), ref, cov, 1.0)["fscore"] for reg, cov in (("union", cu), ("overlap", co))} for s, w in ((a, wa), (b, wb))}
    out["oracle (reference poses)"] = {s: {reg: kd.fscore(kd.voxels(w), ref, cov, 1.0)["fscore"] for reg, cov in (("union", cu), ("overlap", co))} for s, w in ((a, oracle(SA, fA)), (b, oracle(SB, fB)))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dn", type=Path, required=True)
    ap.add_argument("--cache-fov-library", type=Path, required=True)
    ap.add_argument("--cache-fov-canteen", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/phase7/headroom.json")
    ap.add_argument("--only", default=None, help="one pair name (for parallel runs)")
    a = ap.parse_args()
    caches = {"dn": a.cache_dn, "fovl": a.cache_fov_library, "fovc": a.cache_fov_canteen}
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for name, (ck, x, y, sa, sb, same, maps) in JOBS.items():
        if a.only and a.only != name:
            continue
        res[name] = measure(caches[ck], x, y, sa, sb, same, REPO / maps)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
