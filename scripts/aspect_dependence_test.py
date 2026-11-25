"""Aspect-dependence test on SNAIL Radar (design: docs/design/aspect_dependence_test.md).

Evaluation-only: uses SNAIL reference poses. Never imported by core/.

usage:
  python -I scripts/aspect_dependence_test.py --repo . --config experiments/configs/aspect_test.yaml extract
  python -I scripts/aspect_dependence_test.py --repo . --config experiments/configs/aspect_test.yaml analyze
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

COLS_F32 = ("x", "y", "z", "strength", "rng", "az", "bearing", "dop", "vpred")
KEY_OFF = 1 << 20  # voxel index offset; |index| < 2**20 voxels (> 1000 km at 1 m)


# ----------------------------------------------------------------------------- geometry
def quat_xyzw_to_R(q: np.ndarray) -> np.ndarray:
    """[N,4] unit quaternions (x,y,z,w) -> [N,3,3] rotation matrices."""
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def slerp(q0: np.ndarray, q1: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Batch slerp between unit quaternions [N,4] at fractions f [N]; shortest path."""
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float).copy()
    d = np.sum(q0 * q1, axis=1)
    q1[d < 0] *= -1
    d = np.abs(d)
    out = np.empty_like(q0)
    lin = d > 0.9995
    fl = f[lin, None]
    out[lin] = (1 - fl) * q0[lin] + fl * q1[lin]
    th = np.arccos(np.clip(d[~lin], -1, 1))
    s = np.sin(th)
    fn = f[~lin]
    out[~lin] = (np.sin((1 - fn) * th) / s)[:, None] * q0[~lin] + (np.sin(fn * th) / s)[
        :, None
    ] * q1[~lin]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


class SensorTrajectory:
    """World (UTM - origin) pose and velocity of a sensor rigidly attached to the XT32.

    R_w_s = R_w_xt32 @ R_xt32_body @ R_body_s ; p_w_s = p_w_xt32 + R_w_xt32 @ R_xt32_body @ p_body_s
    (T_body_xt32 has zero translation, Body_T_Xt32.m).
    """

    def __init__(self, t, xyz, quat_xyzw, origin, body_R_xt32, body_R_s, body_p_s, max_gap_s):
        self.t = np.asarray(t, float)
        self.q = np.asarray(quat_xyzw, float)
        R_xt_body = np.asarray(body_R_xt32, float).T
        self.M = R_xt_body @ np.asarray(body_R_s, float)  # R_xt32_s
        self.off = R_xt_body @ np.asarray(body_p_s, float)  # p of sensor in xt32 frame
        Rw = quat_xyzw_to_R(self.q)
        self.p = np.asarray(xyz, float) - np.asarray(origin, float) + Rw @ self.off
        self.v = np.gradient(self.p, self.t, axis=0)  # sensor-origin velocity (world)
        self.max_gap = float(max_gap_s)

    def at(self, ts: np.ndarray):
        """-> valid [N] bool, R_w_s [N,3,3], p_w_s [N,3], v_w [N,3]."""
        ts = np.atleast_1d(np.asarray(ts, float))
        i = np.searchsorted(self.t, ts, side="right") - 1
        valid = (i >= 0) & (i < len(self.t) - 1)
        i = np.clip(i, 0, len(self.t) - 2)
        t0, t1 = self.t[i], self.t[i + 1]
        valid &= (t1 - t0) <= self.max_gap
        f = np.clip((ts - t0) / (t1 - t0), 0, 1)
        q = slerp(self.q[i], self.q[i + 1], f)
        R = quat_xyzw_to_R(q) @ self.M
        p = (1 - f)[:, None] * self.p[i] + f[:, None] * self.p[i + 1]
        v = (1 - f)[:, None] * self.v[i] + f[:, None] * self.v[i + 1]
        return valid, R, p, v


def r_cap_m(voxel_m: float, az_accuracy_deg: float, max_range_m: float) -> float:
    """Range at which lateral error (spec azimuth accuracy) reaches half a voxel, capped by spec."""
    return float(min(max_range_m, (voxel_m / 2) / np.tan(np.radians(az_accuracy_deg))))


# ----------------------------------------------------------------------------- voxels
def voxel_keys(x, y, z, vox):
    ix = np.floor(np.asarray(x, float) / vox).astype(np.int64) + KEY_OFF
    iy = np.floor(np.asarray(y, float) / vox).astype(np.int64) + KEY_OFF
    iz = np.floor(np.asarray(z, float) / vox).astype(np.int64) + KEY_OFF
    if (ix.min(initial=KEY_OFF) < 0) or (ix.max(initial=0) >= 2 * KEY_OFF):
        raise ValueError("voxel index out of key range")
    return (ix << 42) | (iy << 21) | iz


def key_ixy(keys):
    keys = np.asarray(keys, np.int64)
    return ((keys >> 42) & 0x1FFFFF) - KEY_OFF, ((keys >> 21) & 0x1FFFFF) - KEY_OFF


def aggregate(keys, frame, value, bearing, xyz=None):
    """Per-voxel stats. Returns dict of arrays sorted by key: key, n, n_frames, median,
    cos_sum, sin_sum (bearing), mean_xyz (if xyz given)."""
    uk, inv = np.unique(keys, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv, minlength=len(uk))
    fu = np.unique(inv.astype(np.int64) * (int(frame.max()) + 1) + frame.astype(np.int64))
    n_frames = np.bincount(fu // (int(frame.max()) + 1), minlength=len(uk))
    order = np.lexsort((value, inv))
    v_sorted = np.asarray(value, float)[order]
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    lo = start + (n - 1) // 2
    hi = start + n // 2
    med = 0.5 * (v_sorted[lo] + v_sorted[hi])
    out = dict(
        key=uk,
        n=n,
        n_frames=n_frames,
        median=med,
        cos_sum=np.bincount(inv, weights=np.cos(bearing), minlength=len(uk)),
        sin_sum=np.bincount(inv, weights=np.sin(bearing), minlength=len(uk)),
    )
    if xyz is not None:
        out["mean_xyz"] = np.stack(
            [np.bincount(inv, weights=c, minlength=len(uk)) / n for c in xyz], axis=1
        )
    return out


def bearing_cos(a: dict, ia, b: dict, ib):
    """cos of the difference between circular-mean bearings of two voxel sets (aligned idx)."""
    ua = np.stack([a["cos_sum"][ia], a["sin_sum"][ia]], 1)
    ub = np.stack([b["cos_sum"][ib], b["sin_sum"][ib]], 1)
    ua /= np.linalg.norm(ua, axis=1, keepdims=True)
    ub /= np.linalg.norm(ub, axis=1, keepdims=True)
    return np.sum(ua * ub, axis=1)


def block_bootstrap_median(d, tiles, n_boot, seed):
    """95% CI of median(d) resampling spatial tiles with replacement."""
    d = np.asarray(d, float)
    ut, tinv = np.unique(tiles, return_inverse=True)
    groups = [np.flatnonzero(tinv == j) for j in range(len(ut))]
    rng = np.random.default_rng(seed)
    meds = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        meds[b] = np.median(d[np.concatenate([groups[j] for j in pick])])
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)), len(ut)


# ----------------------------------------------------------------------------- extract
def _fields_dtype(msg, names):
    fmap = {f.name: f for f in msg.fields}
    for nm in names:
        if nm not in fmap:
            raise ValueError(f"field {nm!r} missing; have {sorted(fmap)}")
        if fmap[nm].datatype != 7 or fmap[nm].count != 1:
            raise ValueError(f"field {nm!r} is not a single float32")
    if msg.is_bigendian:
        raise ValueError("big-endian point cloud")
    return np.dtype(
        dict(
            names=list(names),
            formats=["<f4"] * len(names),
            offsets=[fmap[nm].offset for nm in names],
            itemsize=msg.point_step,
        )
    )


def extract(cfg, repo: Path):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    sys.path.insert(0, str(repo))
    from core.pipeline.datasets.reference import read_snail_full_traj

    ts = get_typestore(Stores.ROS1_NOETIC)
    ch = cfg["choices"]
    root = repo / cfg["data_root"]
    out = repo / cfg["out_dir"] / "cache"
    out.mkdir(parents=True, exist_ok=True)
    body_R_xt32 = np.array(cfg["body_R_xt32"], float)
    body_R_x36d = body_R_xt32 @ np.array(cfg["x36d_R_xt32"], float).T
    max_vox = max([ch["voxel_m"], *ch["sensitivity_voxel_m"]])
    trajs = {
        r: read_snail_full_traj(root / "full_trajs" / s / "utm50r_T_xt32.txt")
        for r, s in cfg["sessions"].items()
    }
    origin = np.round(trajs["S"].xyz[0])
    (out / "origin.json").write_text(json.dumps(origin.tolist()))
    for role, seq in cfg["sessions"].items():
        date = seq.split("/")[0][:8]
        tr = trajs[role]
        sens = {}
        for name, sc in cfg["sensors"].items():
            rots = sc["x36d_R_sensor"]
            if "default" in rots:
                key = "default"
            elif date in rots:
                key = date
            else:
                raise ValueError(f"{name}: no extrinsic branch configured for date {date}")
            body_R_s = body_R_x36d @ np.array(rots[key], float)
            st = SensorTrajectory(
                tr.t,
                tr.xyz,
                tr.quat_xyzw,
                origin,
                body_R_xt32,
                body_R_s,
                sc["body_p_sensor"],
                ch["max_interp_gap_s"],
            )
            d = out / role / name
            d.mkdir(parents=True, exist_ok=True)
            for f in d.glob("*.bin"):
                f.unlink()
            sens[sc["topic"]] = dict(
                name=name,
                sc=sc,
                st=st,
                dir=d,
                rot_key=key,
                files={c: open(d / f"{c}.bin", "ab") for c in (*COLS_F32, "frame")},
                rcap=r_cap_m(max_vox, sc["az_accuracy_deg"], sc["max_range_m"]),
                n_frames=0,
                n_kept_frames=0,
                drop_pose=0,
                drop_slow=0,
                n_pts=0,
                n_kept=0,
                empty=0,
                nonmono=0,
                last_t=-np.inf,
                dtype=None,
            )
        bag = root / f"{seq}.bag"
        t0 = time.time()
        with Reader(bag) as r:
            conns = [c for c in r.connections if c.topic in sens]
            if {c.topic for c in conns} != set(sens):
                raise ValueError(f"{bag}: missing topics {set(sens) - {c.topic for c in conns}}")
            for c, _, raw in r.messages(connections=conns):
                s = sens[c.topic]
                sc = s["sc"]
                m = ts.deserialize_ros1(raw, c.msgtype)
                s["n_frames"] += 1
                fidx = s["n_frames"] - 1
                t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                if t <= s["last_t"]:
                    s["nonmono"] += 1
                s["last_t"] = max(s["last_t"], t)
                n = m.width * m.height
                if n == 0:
                    s["empty"] += 1
                    continue
                if s["dtype"] is None:
                    s["dtype"] = _fields_dtype(m, ("x", "y", "z", sc["strength"], sc["doppler"]))
                a = np.frombuffer(m.data, dtype=s["dtype"], count=n)
                valid, R, p, v = s["st"].at(t)
                if not valid[0]:
                    s["drop_pose"] += 1
                    continue
                R, p, v = R[0], p[0], v[0]
                if np.linalg.norm(v) < ch["v_min_mps"]:
                    s["drop_slow"] += 1
                    continue
                xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
                rng = np.linalg.norm(xyz, axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
                    el = np.degrees(np.arcsin(np.clip(xyz[:, 2] / rng, -1, 1)))
                strength = a[sc["strength"]].astype(np.float64)
                dop = a[sc["doppler"]].astype(np.float64)
                keep = (
                    np.isfinite(xyz).all(1)
                    & np.isfinite(strength)
                    & np.isfinite(dop)
                    & (rng > 0)
                    & (rng <= s["rcap"])
                    & (np.abs(az) <= sc["az_half_fov_deg"])
                    & (np.abs(el) <= sc["el_half_fov_deg"])
                )
                s["n_pts"] += n
                if not keep.any():
                    continue
                xyz, rng, az = xyz[keep], rng[keep], az[keep]
                u = xyz / rng[:, None]
                vs = R.T @ v  # sensor velocity in sensor frame
                pw = xyz @ R.T + p
                cols = dict(
                    x=pw[:, 0],
                    y=pw[:, 1],
                    z=pw[:, 2],
                    strength=strength[keep],
                    rng=rng,
                    az=az,
                    bearing=np.arctan2(pw[:, 1] - p[1], pw[:, 0] - p[0]),
                    dop=dop[keep],
                    vpred=u @ vs,
                )
                for cname in COLS_F32:
                    np.asarray(cols[cname], np.float32).tofile(s["files"][cname])
                np.full(len(rng), fidx, np.int32).tofile(s["files"]["frame"])
                s["n_kept"] += len(rng)
                s["n_kept_frames"] += 1
        for s in sens.values():
            for f in s["files"].values():
                f.close()
            meta = {
                k: s[k]
                for k in (
                    "name",
                    "rot_key",
                    "rcap",
                    "n_frames",
                    "n_kept_frames",
                    "drop_pose",
                    "drop_slow",
                    "n_pts",
                    "n_kept",
                    "empty",
                    "nonmono",
                )
            }
            meta.update(role=role, seq=seq)
            (s["dir"] / "meta.json").write_text(json.dumps(meta, indent=1))
            print(json.dumps(meta), flush=True)
        print(f"{role} {seq} extracted in {time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------- analyze
def load_cols(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    n = meta["n_kept"]
    cols = {c: np.memmap(d / f"{c}.bin", dtype=np.float32, mode="r", shape=(n,)) for c in COLS_F32}
    cols["frame"] = np.memmap(d / "frame.bin", dtype=np.int32, mode="r", shape=(n,))
    return meta, cols


def doppler_model(cols):
    dop = np.asarray(cols["dop"], float)
    vp = np.asarray(cols["vpred"], float)
    med_minus = float(np.median(np.abs(dop - vp)))
    med_plus = float(np.median(np.abs(dop + vp)))
    sign = 1.0 if med_minus <= med_plus else -1.0
    res = dop - sign * vp
    med = float(np.median(res))
    sigma = float(1.4826 * np.median(np.abs(res - med)))
    return dict(
        sign=sign,
        med_abs_res_sign_plus=med_minus,
        med_abs_res_sign_minus=med_plus,
        med_abs_doppler=float(np.median(np.abs(dop))),
        med_abs_vpred=float(np.median(np.abs(vp))),
        res_median=med,
        sigma=sigma,
    ), res.astype(np.float32)


def strength_table(samples_rng, samples_az, samples_s, ch, sc):
    rb = ch["range_bin_m"]
    ab = ch["azimuth_bin_deg"]
    nr = int(np.ceil(sc["max_range_m"] / rb)) + 1
    na = int(np.ceil(2 * sc["az_half_fov_deg"] / ab)) + 1
    ri = np.clip((samples_rng / rb).astype(int), 0, nr - 1)
    ai = np.clip(((samples_az + sc["az_half_fov_deg"]) / ab).astype(int), 0, na - 1)
    flat = ri * na + ai
    order = np.lexsort((samples_s, flat))
    fs, ss = flat[order], samples_s[order]
    cnt = np.bincount(fs, minlength=nr * na)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    T = np.full(nr * na, np.nan)
    ok = cnt >= ch["min_bin_count"]
    T[ok] = 0.5 * (ss[start[ok] + (cnt[ok] - 1) // 2] + ss[start[ok] + cnt[ok] // 2])
    return T, nr, na


def apply_table(T, nr, na, rng, az, ch, sc):
    ri = np.clip((rng / ch["range_bin_m"]).astype(int), 0, nr - 1)
    ai = np.clip(((az + sc["az_half_fov_deg"]) / ch["azimuth_bin_deg"]).astype(int), 0, na - 1)
    return T[ri * na + ai]


def nn_voxel_mean_dist(a: dict, b: dict, vox: float):
    """Median distance from each voxel-mean in a to the nearest voxel-mean in b among the 27
    neighbouring voxels (alignment check)."""
    best = np.full(len(a["key"]), np.inf)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k = a["key"] + (dx << 42) + (dy << 21) + dz
                j = np.searchsorted(b["key"], k)
                j = np.clip(j, 0, len(b["key"]) - 1)
                hit = b["key"][j] == k
                dist = np.linalg.norm(a["mean_xyz"] - b["mean_xyz"][j], axis=1)
                best = np.where(hit, np.minimum(best, dist), best)
    f = np.isfinite(best)
    return float(np.median(best[f])), float(f.mean())


def analyze_sensor(cfg, repo, name, out, plots):
    ch = cfg["choices"]
    sc = cfg["sensors"][name]
    cache = repo / cfg["out_dir"] / "cache"
    roles = list(cfg["sessions"])
    data, metas = {}, {}
    for r in roles:
        metas[r], data[r] = load_cols(cache / r / name)
    rep = dict(
        sensor=name,
        strength=sc["strength"],
        sessions=dict(cfg["sessions"]),
        extract=metas,
        doppler={},
        settings=[],
    )
    res = {}
    for r in roles:
        rep["doppler"][r], res[r] = doppler_model(data[r])
    voxels = [ch["voxel_m"], *ch["sensitivity_voxel_m"]]
    ks = [ch["k_sigma"], *ch["sensitivity_k_sigma"]]
    rng_gen = np.random.default_rng(ch["seed"])
    for k in ks:
        static = {
            r: np.abs(res[r] - rep["doppler"][r]["res_median"]) <= k * rep["doppler"][r]["sigma"]
            for r in roles
        }
        # strength table pooled over sessions (subsample), then per-session median removal
        samp = []
        for r in roles:
            idx = np.flatnonzero(static[r])
            m = min(len(idx), ch["table_sample_per_session"])
            idx = np.sort(rng_gen.choice(idx, m, replace=False))
            samp.append(
                (
                    np.asarray(data[r]["rng"])[idx],
                    np.asarray(data[r]["az"])[idx],
                    np.asarray(data[r]["strength"])[idx],
                )
            )
        T, nr, na = strength_table(*(np.concatenate(z).astype(float) for z in zip(*samp)), ch, sc)
        resid = {}
        for r in roles:
            base = apply_table(
                T,
                nr,
                na,
                np.asarray(data[r]["rng"], float),
                np.asarray(data[r]["az"], float),
                ch,
                sc,
            )
            rr = (np.asarray(data[r]["strength"], float) - base).astype(np.float32)
            del base
            okr = static[r] & np.isfinite(rr)
            off = float(np.median(rr[okr]))
            rr -= np.float32(off)
            resid[r] = (rr, okr, off)
        table_by_range = [
            (
                float(np.nanmedian(T[i * na : (i + 1) * na]))
                if np.isfinite(T[i * na : (i + 1) * na]).any()
                else None
            )
            for i in range(nr)
        ]
        for vox in voxels:
            if k != ch["k_sigma"] and vox != ch["voxel_m"]:
                continue  # sensitivity: vary one choice at a time
            rcap = r_cap_m(vox, sc["az_accuracy_deg"], sc["max_range_m"])
            agg = {}
            for r in roles:
                rr, okr, _ = resid[r]
                msk = okr & (np.asarray(data[r]["rng"]) <= rcap)
                idx = np.flatnonzero(msk)
                x, y, z = (np.asarray(data[r][c])[idx].astype(float) for c in ("x", "y", "z"))
                a = aggregate(
                    voxel_keys(x, y, z, vox),
                    np.asarray(data[r]["frame"])[idx],
                    rr[idx],
                    np.asarray(data[r]["bearing"])[idx].astype(float),
                    xyz=(x, y, z),
                )
                good = a["n_frames"] >= ch["min_frames"]
                agg[r] = {kk: vv[good] for kk, vv in a.items()}
            common = np.intersect1d(
                np.intersect1d(agg["R"]["key"], agg["S"]["key"]), agg["D"]["key"]
            )
            ix = {r: np.searchsorted(agg[r]["key"], common) for r in roles}
            c_rs = bearing_cos(agg["R"], ix["R"], agg["S"], ix["S"])
            c_sd = bearing_cos(agg["S"], ix["S"], agg["D"], ix["D"])
            P = {r: agg[r]["median"][ix[r]] for r in roles}
            a_v = np.abs(P["R"] - P["S"])
            c_v = np.abs(P["D"] - P["S"])
            rd_v = np.abs(P["R"] - P["D"])
            gx, gy = key_ixy(common)
            tiles = (np.floor(gx * vox / ch["block_m"]).astype(np.int64) << 32) + np.floor(
                gy * vox / ch["block_m"]
            ).astype(np.int64)
            sc_ = ch["same_cos"]

            def test(mask, label):
                n = int(mask.sum())
                if n == 0:
                    return dict(label=label, n_voxels=0)
                d = a_v[mask] - c_v[mask]
                lo, hi, nt = block_bootstrap_median(d, tiles[mask], ch["n_boot"], ch["seed"])
                return dict(
                    label=label,
                    n_voxels=n,
                    n_tiles=nt,
                    median_a=float(np.median(a_v[mask])),
                    median_c=float(np.median(c_v[mask])),
                    median_RD=float(np.median(rd_v[mask])),
                    median_diff=float(np.median(d)),
                    ci95=[lo, hi],
                )

            main = test((c_rs < -sc_) & (c_sd > sc_), "main: R-S opposite, S-D same")
            neg = test((c_rs > sc_) & (c_sd > sc_), "negative control: R-S same, S-D same")
            align = {
                f"{p}-{q}": nn_voxel_mean_dist(agg[p], agg[q], vox)
                for p, q in (("S", "D"), ("R", "S"))
            }
            rep["settings"].append(
                dict(
                    voxel_m=vox,
                    k_sigma=k,
                    r_cap_m=rcap,
                    session_offset=dict((r, resid[r][2]) for r in roles),
                    static_fraction={r: float(static[r].mean()) for r in roles},
                    valid_voxels={r: int(len(agg[r]["key"])) for r in roles},
                    common_voxels=int(len(common)),
                    relation_counts=dict(
                        RS_opp=int((c_rs < -sc_).sum()),
                        RS_same=int((c_rs > sc_).sum()),
                        SD_same=int((c_sd > sc_).sum()),
                        SD_opp=int((c_sd < -sc_).sum()),
                    ),
                    alignment_median_nn_m={kk: vv[0] for kk, vv in align.items()},
                    alignment_hit_fraction={kk: vv[1] for kk, vv in align.items()},
                    strength_table_median_by_range_bin=table_by_range,
                    main=main,
                    negative_control=neg,
                )
            )
            print(
                f"[{name}] voxel {vox} k {k}: {json.dumps(rep['settings'][-1]['main'])} | "
                f"{json.dumps(rep['settings'][-1]['negative_control'])}",
                flush=True,
            )
            if plots and vox == ch["voxel_m"] and k == ch["k_sigma"]:
                _plot(
                    out / f"{name}_main.png",
                    a_v,
                    c_v,
                    (c_rs < -sc_) & (c_sd > sc_),
                    (c_rs > sc_) & (c_sd > sc_),
                    sc["strength"],
                    name,
                )
    rep["verdict"] = verdict(rep, ch)
    return rep


def verdict(rep, ch):
    s = {(x["voxel_m"], x["k_sigma"]): x for x in rep["settings"]}
    m = s[(ch["voxel_m"], ch["k_sigma"])]
    if m["main"]["n_voxels"] < ch["min_voxels"]:
        return "INCONCLUSIVE (too few voxels in main setting)"
    if m["negative_control"].get("n_voxels", 0) == 0:
        return "INCONCLUSIVE (no negative-control voxels)"
    if m["negative_control"]["ci95"][0] > 0:
        return "INVALID (negative control CI above 0)"
    if m["main"]["ci95"][0] <= 0:
        return "NEGATIVE"
    for x in rep["settings"]:
        if x["main"]["n_voxels"] < ch["min_voxels"]:
            continue
        if x["negative_control"].get("n_voxels", 0) and x["negative_control"]["ci95"][0] > 0:
            return "INCONCLUSIVE (negative control fails in a sensitivity setting)"
        if x["main"]["ci95"][0] <= 0:
            return "INCONCLUSIVE (main CI not above 0 in a sensitivity setting)"
    return "POSITIVE"


def _plot(path, a_v, c_v, mmain, mneg, label, name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    hi = np.percentile(np.concatenate([a_v[mmain], c_v[mmain]]), 99) if mmain.any() else 1
    bins = np.linspace(0, hi, 60)
    for axx, msk, title in (
        (ax[0], mmain, "main (R-S opposite, S-D same)"),
        (ax[1], mneg, "negative control (both same)"),
    ):
        axx.hist(a_v[msk], bins, alpha=0.6, label="|R - S| (same day)")
        axx.hist(c_v[msk], bins, alpha=0.6, label="|D - S| (different day, same side)")
        axx.set_title(f"{name}: {title}, n={int(msk.sum())}")
        axx.set_xlabel(f"|difference of voxel median residual {label}|")
        axx.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("step", choices=("extract", "analyze"))
    ap.add_argument("--sensors", nargs="*", default=None)
    args = ap.parse_args()
    import yaml

    repo = args.repo.resolve()
    cfg = yaml.safe_load((repo / args.config).read_text())
    if args.step == "extract":
        extract(cfg, repo)
        return
    out = repo / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "status",
                "--porcelain",
                "--",
                "scripts",
                "experiments/configs",
            ],
            capture_output=True,
            text=True,
        ).stdout
        sha += "-dirty" if dirty.strip() else ""
    except Exception:  # noqa: BLE001
        sha = "unknown"
    report = dict(git=sha, config=str(args.config), choices=cfg["choices"], sensors={})
    for name in args.sensors or list(cfg["sensors"]):
        report["sensors"][name] = analyze_sensor(cfg, repo, name, out, plots=True)
        print(f"[{name}] VERDICT: {report['sensors'][name]['verdict']}", flush=True)
    (out / "aspect_test.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
