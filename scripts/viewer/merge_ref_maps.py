"""Give the three-session NTU scene (build_multi.py) the coloured LiDAR reference maps of its single-session scenes.

build_multi.py draws every session in the reference track frame shifted to the track centre, which is not the frame of the
single-session scenes (a rotation plus a shift per session). The map of each session is moved into the three-session frame
by the rigid 2-D transform that best matches that session's reference track in the two scenes (iterated nearest point); the residual of
the match is printed and stored in the manifest. Heights are the single scenes' sensor-relative heights placed on the 1.8 m sensor height of
the three-session scene. Display only: the method never reads any of this.

usage: python scripts/viewer/merge_ref_maps.py --scene outputs/viewer/ntu_loops123 --singles ntu_loop1 ntu_loop2 ntu_loop3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SENSOR_HEIGHT_M = 1.8


def rigid(a, b):
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    R = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, mb - R @ ma


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--singles", nargs="+", required=True)
    ap.add_argument("--per-session", type=int, default=250000)
    a = ap.parse_args()
    root = a.scene.parent
    man = json.loads((a.scene / "manifest.json").read_text())
    rng = np.random.default_rng(0)
    maps, cols, births, sids, resid = [], [], [], [], {}
    for k, name in enumerate(a.singles):
        one = root / name
        m = (
            np.fromfile(a.scene / f"session_{k}" / "traj_ref.f32", "<f4")
            .reshape(-1, 3)[:, :2]
            .astype(float)
        )
        o = (
            np.fromfile(one / "session_day" / "traj_ref.f32", "<f4")
            .reshape(-1, 3)[:, :2]
            .astype(float)
        )
        idx = (
            np.interp(np.linspace(0, 1, len(o)), np.linspace(0, 1, len(m)), np.arange(len(m)))
            .round()
            .astype(int)
        )
        R, t = rigid(m[idx], o)  # multi -> single
        tree = cKDTree(o)
        for _ in range(30):
            _, i = tree.query(m @ R.T + t)
            R, t = rigid(m, o[i])
        d, _ = tree.query(m @ R.T + t)
        resid[name] = {
            "median_m": round(float(np.median(d)), 2),
            "p90_m": round(float(np.percentile(d, 90)), 2),
        }
        P = np.fromfile(one / "ref_map.f32", "<f4").reshape(-1, 3).astype(float)
        C = np.fromfile(one / "ref_rgb.u8", np.uint8).reshape(-1, 4)
        B = np.fromfile(
            one / "ref_birth.f32", "<f4"
        )  # seconds into that session when its LiDAR first saw the point
        zs = float(
            json.loads((one / "manifest.json").read_text())["sessions"][0]["sensor_height_m"]
        )
        xy = (P[:, :2] - t) @ R  # single -> multi: R^T (x - t)
        Q = np.c_[xy, P[:, 2] - zs + SENSOR_HEIGHT_M]
        sel = rng.choice(len(Q), min(a.per_session, len(Q)), replace=False)
        maps.append(Q[sel])
        cols.append(C[sel])
        sids.append(np.full(len(sel), k))
        births.append(
            np.minimum(B[sel], man["sessions"][k]["duration_s"])
        )  # the multi-session clock ends slightly earlier
        print(name, resid[name], flush=True)
    # all sessions start at t = 0 on the shared timeline, so the map is revealed as each session sees it: sort by birth
    Q, C, B = (
        np.concatenate(maps).astype("<f4"),
        np.concatenate(cols),
        np.concatenate(births).astype("<f4"),
    )
    order = np.argsort(B, kind="stable")
    Q, C, B, S = Q[order], C[order], B[order], np.concatenate(sids)[order]
    B.tofile(a.scene / "ref_birth.f32")

    # Own / Placed / Fused stages of the viewer: each point is carried by the pose of the session that saw it, at the frame where it was
    # first seen (a rigid 2-D move from the session's reference pose to its pose in that stage), so in the own-frames stage every
    # session's map sits in its own odometry frame and the sessions are not merged until Placed / Fused.
    def yaw(xy):
        h = np.zeros(len(xy))
        for f in range(len(xy)):
            lo, hi = max(0, f - 8), min(len(xy) - 1, f + 8)
            h[f] = np.arctan2(xy[hi, 1] - xy[lo, 1], xy[hi, 0] - xy[lo, 0])
        return h

    out = {n: Q.copy() for n in ("own", "placed", "fused")}
    for k in range(len(a.singles)):
        sd = a.scene / f"session_{k}"
        ft = np.fromfile(sd / "frame_t.f32", "<f4")
        ref = np.fromfile(sd / "traj_ref.f32", "<f4").reshape(-1, 3).astype(float)
        hr = yaw(ref[:, :2])
        m = S == k
        f = np.clip(np.searchsorted(ft, B[m]) - 1, 0, len(ft) - 1)
        for n in out:
            tr = np.fromfile(sd / f"traj_{n}.f32", "<f4").reshape(-1, 3).astype(float)
            hs = np.fromfile(sd / f"head_{n}.f32", "<f4").astype(float)
            d = hs[f] - hr[f]
            rel = Q[m, :2].astype(float) - ref[f, :2]
            c, s_ = np.cos(d), np.sin(d)
            out[n][m, 0] = tr[f, 0] + c * rel[:, 0] - s_ * rel[:, 1]
            out[n][m, 1] = tr[f, 1] + s_ * rel[:, 0] + c * rel[:, 1]
    for n, v in out.items():
        v.astype("<f4").tofile(a.scene / f"ref_{n}.f32")
    Q.tofile(a.scene / "ref_map.f32")
    C.tofile(a.scene / "ref_rgb.u8")
    man["reference_map"].update(
        {
            "points": int(len(Q)),
            "voxel_m": 0.25,
            "ground_z": float(np.percentile(Q[:, 2], 3)),
            "bounds": [Q.min(0).tolist(), Q.max(0).tolist()],
            "rgb_file": "ref_rgb.u8",
            "birth_file": "ref_birth.f32",
            "stage_files": {
                "own": "ref_own.f32",
                "placed": "ref_placed.f32",
                "fused": "ref_fused.f32",
            },
            "rgb_source": "RGB camera images projected with the dataset calibration; each session's map placed by matching its reference track",
            "placement_residual_m": resid,
        }
    )
    # the three-session scene keeps its radar layers and the own / placed / fused stages: the map is a backdrop for them
    man.pop("hide_radar_map", None)
    man.pop("sensor_note", None)
    (a.scene / "manifest.json").write_text(json.dumps(man))
    print(f"{len(Q)} map points ({int((C[:, 3] > 0).sum())} coloured)")


if __name__ == "__main__":
    main()
