"""Phase 6: the 20-query retrieval review for Ken, with the FINAL pipeline (reference only for the correctness column and the border colours).

20 random revisit queries of the NTU sessions (10 same-direction, 10 opposite by the reference heading): ring candidates (top-5 of the 30), the verified best candidate, its
correlation contrast / agreement, whether it is accepted by the final rule (contrast >= 3, agreement >= 4), the reference distance between the two keyframes and the translation
error of the fitted relative pose.  Writes a CSV and a contact sheet (query window red, registered onto the database window blue; green border = accepted and correct within 20 m,
red = accepted but wrong, grey = rejected).

usage: PYTHONPATH=. python experiments/phase6/review_sheet.py --repo . --payload <dir> --pts <ptsets> --variant az30_rio_win150c100_ctrS --out <dir> [--M 128]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--payload", type=Path, required=True)
    ap.add_argument("--pts", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--M", type=int, default=128)
    a = ap.parse_args()
    repo = a.repo.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    ae = _load(HERE / "admm_eval.py", "admm_eval")
    pc = _load(HERE / "payload_compare.py", "payload_compare")
    ref_T = ae.m.make_ref_transform(ae.m.cpe.pae.tcd.inv._livox_extrinsic(repo))
    S = {n: ae.m.load_session(repo, n) for n in ae.NAMES}
    rng = np.random.default_rng(7)
    pairs = [(A, B) for A in ae.NAMES for B in ae.NAMES if A != B]
    cand = {"same": [], "opposite": []}
    for A, B in pairs:
        dd = np.linalg.norm(S[A]["ref_xy"][:, None] - S[B]["ref_xy"][None], axis=-1)
        nn = dd.argmin(1)
        rel = np.abs(np.degrees(np.angle(np.exp(1j * (S[B]["ref_yaw"][nn] - S[A]["ref_yaw"])))))
        for q in np.flatnonzero(dd.min(1) <= 10.0):
            if rel[q] < 45:
                cand["same"].append((A, B, int(q)))
            elif rel[q] > 135:
                cand["opposite"].append((A, B, int(q)))
    chosen = [(c, *cand[c][i]) for c in ("same", "opposite") for i in rng.choice(len(cand[c]), 10, replace=False)]
    rows, panels = [], []
    cache = {}
    for cls, A, B, q in chosen:
        if (A, B) not in cache:
            PA, PB = dict(np.load(a.pts / f"pts_ntu_{A}_oculii.npz")), dict(np.load(a.pts / f"pts_ntu_{B}_oculii.npz"))
            D = np.load(repo / "outputs/p5_snail/variants" / a.variant / f"dist_ntu_{A}_oculii__ntu_{B}_oculii.npz")["FUSED_W7"]
            z = np.load(a.payload / f"constraints_points_{a.M}_{A}__{B}.npz")
            cache[(A, B)] = (pc.windows_points(PA, a.M), pc.windows_points(PB, a.M), D, z)
        WA, WB, D, z = cache[(A, B)]
        i = int(np.flatnonzero(z["q"] == q)[0])
        k, zz, contrast, agree = int(z["k"][i]), z["z"][i], float(z["contrast"][i]), int(z["agree"][i])
        accepted = contrast >= 3 and agree >= 4
        top5 = [int(x) for x in np.argsort(D[q])[:5]]
        ref_d = lambda kk: float(np.linalg.norm(S[A]["ref_xy"][q] - S[B]["ref_xy"][kk]))
        g = ref_T(S[A]["ref_xy"][q], S[A]["ref_yaw"][q], S[B]["ref_xy"][k], S[B]["ref_yaw"][k])
        err = float(np.linalg.norm(zz[:2] - g[:2]))
        rows.append([cls, f"{A}->{B}", q, " ".join(f"{t}({ref_d(t):.0f}m)" for t in top5), k, round(ref_d(k), 1), round(contrast, 1), agree, accepted, round(err, 1), "correct" if err <= 20 else "WRONG"])
        c, s = np.cos(zz[2]), np.sin(zz[2])
        panels.append((WA[q] @ np.array([[c, s], [-s, c]]) + zz[:2], WB[k], accepted, err, cls, A, B, q, contrast, agree))
    with open(a.out / "review_20_queries.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "pair", "query_kf", "ring_top5 kf(ref distance)", "verified_kf", "ref_distance_m", "contrast", "agree_of_5", "accepted", "relative_pose_error_m", "verdict(<=20m)"])
        w.writerows(rows)
    fig, axs = plt.subplots(4, 5, figsize=(20, 16))
    for ax, (wa, wb, acc, err, cls, A, B, q, ct, ag) in zip(axs.ravel(), panels):
        ax.scatter(wb[:, 1], wb[:, 0], s=1, c="tab:blue", alpha=.5)
        ax.scatter(wa[:, 1], wa[:, 0], s=1, c="tab:red", alpha=.5)
        ax.set_aspect("equal")
        ax.set_xlim(-120, 120)
        ax.set_ylim(-120, 120)
        ax.set_xticks([])
        ax.set_yticks([])
        col = "grey" if not acc else ("green" if err <= 20 else "red")
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(4)
        ax.set_title(f"{cls} {A[-1]}->{B[-1]} kf{q}  contrast {ct:.1f} agree {ag}  err {err:.1f} m", fontsize=9)
    fig.suptitle("20-query review (final pipeline): query window (red) registered onto the database window (blue); green = accepted & correct (<= 20 m), red = accepted & wrong, grey = rejected")
    fig.tight_layout()
    fig.savefig(a.out / "review_sheet.png", dpi=80)
    acc = [r for r in rows if r[8]]
    print(f"accepted {len(acc)} of 20; correct among accepted {sum(r[10] == 'correct' for r in acc)}; rejected {20 - len(acc)} (of which would-be correct {sum(r[10] == 'correct' for r in rows if not r[8])})")
    for cls in ("same", "opposite"):
        rr = [r for r in rows if r[0] == cls]
        print(cls, "accepted", sum(r[8] for r in rr), "of 10 | accepted-correct", sum(r[8] and r[10] == "correct" for r in rr), "| verified best within 10 m of the true place (any acceptance)", sum(r[5] <= 10 for r in rr))
    print("ring top-5 contained a place within 10 m:", sum(any(float(t.split('(')[1][:-2]) <= 10 for t in r[3].split()) for r in rows), "of 20")


if __name__ == "__main__":
    main()
