"""E6 edge precision: residual of every measured relative transform vs the reference-trajectory relative transform.
Reference has positions only (SNAIL) -> reference yaw = tangent of the reference track (central difference over +-2 keyframes); NTU uses the dataset's reference yaw (+ livox extrinsic frame as in load_ntu).
Threshold: 3 sigma of the stated whitening (1.39 m, 0.91 deg), i.e. 4.17 m and 2.73 deg. Cross-tabulated with E1's final GNC weights."""

import csv
import glob
import json
import numpy as np
from common import REPO, load, meta, run_dir
from core.consensus.trajectory_pgo import relative, wrap


def latest(exp):
    return sorted(glob.glob(str(REPO / f"gv2_runs/runs/{exp}/*")))[-1]


def tangent_yaw(xy, h=2):
    n = len(xy)
    lo = np.clip(np.arange(n) - h, 0, n - 1)
    hi = np.clip(np.arange(n) + h, 0, n - 1)
    d = xy[hi] - xy[lo]
    return np.arctan2(d[:, 1], d[:, 0])


def main():
    out = run_dir("E6")
    summary = {}
    for ds in ("snail", "ntu"):
        D = load(ds)
        if ds == "ntu":
            ae = D["ee"].ae
            names = D["names"]
            ref_yaw = [ae.m.load_session(REPO, n)["ref_yaw"] for n in names]
            ref_src = "dataset reference yaw"
        else:
            ref_yaw = [tangent_yaw(r) for r in D["ref"]]
            ref_src = "tangent of reference track (+-2 keyframes)"
        w = np.load(latest(f"E1/{ds}") + "/edge_weights.npz")["w"] > 0.5
        rows = []
        for k, e in enumerate(D["E"]):
            A = np.array([*D["ref"][e.pa][e.ia], ref_yaw[e.pa][e.ia]])
            B = np.array([*D["ref"][e.pb][e.ib], ref_yaw[e.pb][e.ib]])
            zt = relative(A, B)
            r = e.z - zt
            rows.append(
                dict(
                    edge=k,
                    pa=e.pa,
                    ia=e.ia,
                    pb=e.pb,
                    ib=e.ib,
                    same_session=int(e.pa == e.pb),
                    z_x=e.z[0],
                    z_y=e.z[1],
                    z_yaw_deg=np.degrees(e.z[2]),
                    ref_x=zt[0],
                    ref_y=zt[1],
                    ref_yaw_deg=np.degrees(zt[2]),
                    trans_err_m=float(np.hypot(r[0], r[1])),
                    rot_err_deg=float(np.degrees(abs(wrap(r[2])))),
                    z_norm=float(np.hypot(e.z[0], e.z[1])),
                    ref_norm=float(np.hypot(zt[0], zt[1])),
                    norm_diff_m=float(abs(np.hypot(e.z[0], e.z[1]) - np.hypot(zt[0], zt[1]))),
                    gnc_kept=int(w[k]),
                )
            )
        T, R_ = np.array([r["trans_err_m"] for r in rows]), np.array(
            [r["rot_err_deg"] for r in rows]
        )
        ND = np.array([r["norm_diff_m"] for r in rows])
        bad_t = T > 3 * 1.39
        bad_r = R_ > 3 * 0.91
        bad = bad_t | bad_r
        kept = np.array([r["gnc_kept"] for r in rows], bool)

        def pct(a):
            return {f"p{q}": float(np.percentile(a, q)) for q in (50, 75, 90, 95, 99)} | {
                "mean": float(a.mean()),
                "max": float(a.max()),
            }

        summary[ds] = dict(
            n_edges=len(rows),
            ref_yaw_source=ref_src,
            trans_err_m=pct(T),
            rot_err_deg=pct(R_),
            norm_diff_m=pct(ND),
            frac_beyond_3sigma_trans=float(bad_t.mean()),
            frac_beyond_3sigma_rot=float(bad_r.mean()),
            frac_beyond_3sigma_either=float(bad.mean()),
            crosstab=dict(
                wrong_kept=int((bad & kept).sum()),
                wrong_rejected=int((bad & ~kept).sum()),
                good_kept=int((~bad & kept).sum()),
                good_rejected=int((~bad & ~kept).sum()),
            ),
            rejected_edges=int((~kept).sum()),
            within_session_edges=int(sum(r["same_session"] for r in rows)),
        )
        if ds == "snail":
            summary[ds][
                "note"
            ] = "SNAIL reference yaw is the track tangent, so rot_err includes tangent-vs-heading mismatch; norm_diff_m is yaw-free."
        with (out / f"edge_residuals_{ds}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            [wr.writerow(r) for r in rows]
        print(ds, json.dumps(summary[ds]["crosstab"]), flush=True)
    (out / "edge_precision.json").write_text(json.dumps(summary, indent=2))
    (out / "meta.json").write_text(json.dumps(meta(), indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
