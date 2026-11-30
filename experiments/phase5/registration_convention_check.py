"""Identify the convention of refpose_wide against the reference-implied transform (reference used to identify a convention only).

For revisits (q, c) with c a true place (reference within 10 m) found in the registration's candidate list, map q-local points with
 (i)  the reference-implied transform (aligned keyframes_gt pose + radar->livox extrinsic), 2-D, and
 (ii) each candidate reading of the registration (rot_deg, shift_m):
      A  x_c = R(+rot) x_q + shift      B  x_c = R(-rot) x_q + shift
      C  x_c = R(+rot)^T (x_q - shift)  D  x_c = R(-rot)^T (x_q - shift)
      E  x_q = R(rot) x_c + shift  == C ;  plus swapped-axes variants (x,y)->(y,x) of A-D
and report the median distance between the two mappings over a fixed grid of q-local points (a +-60 m square, 10 m grid).
"""
import sys, importlib.util
from pathlib import Path
import numpy as np

repo = Path(".").resolve(); sys.path.insert(0, str(repo))
spec = importlib.util.spec_from_file_location("tcd", repo / "experiments/phase5/train_cluster_descriptor.py")
tcd = importlib.util.module_from_spec(spec); spec.loader.exec_module(tcd)
lde, inv = tcd.lde, tcd.inv
E = inv._livox_extrinsic(repo)
R2 = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
psiE = np.arctan2(E[1, 0], E[0, 0])
g = np.arange(-60, 61, 10.0); GRID = np.array([[x, y] for x in g for y in g])


def ref_map(xy_q, yaw_q, xy_c, yaw_c, X):
    """q-local 2-D points -> c-local 2-D points through the reference world frame (radar -> body = E)."""
    body_q = (R2(psiE) @ X.T).T + E[:2, 3]
    w = xy_q + (R2(yaw_q) @ body_q.T).T
    body_c = (R2(-yaw_c) @ (w - xy_c).T).T
    return (R2(-psiE) @ (body_c - E[:2, 3]).T).T


def readings(rot_deg, sh, X):
    a = np.radians(rot_deg)
    sw = lambda P: P[:, ::-1]
    out = {"A: R(+rot)x+s": (R2(a) @ X.T).T + sh, "B: R(-rot)x+s": (R2(-a) @ X.T).T + sh,
           "C: R(+rot)^T(x-s)": (R2(a).T @ (X - sh).T).T, "D: R(-rot)^T(x-s)": (R2(-a).T @ (X - sh).T).T}
    for k, f in (("A", lambda: (R2(a) @ sw(X).T).T + sh), ("B", lambda: (R2(-a) @ sw(X).T).T + sh)):
        out[f"{k}-swapped-input"] = f()
    return out


reg_dir = repo / f"outputs/p5_snail/variants/{lde.BASE}_reg"
for A, B, lab in (("ntu_loop2_oculii", "ntu_loop3_oculii", "same"), ("ntu_loop1_oculii", "ntu_loop3_oculii", "opp"), ("ntu_loop3_oculii", "ntu_loop1_oculii", "opp")):
    ga = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{A}/keyframes_gt.npz")
    gb = np.load(repo / f"outputs/p5_snail/variants/{lde.BASE}/{B}/keyframes_gt.npz")
    rp = np.load(reg_dir / f"refpose_wide_{A}__{B}.npz")
    dd = np.linalg.norm(ga["xy"][:, None] - gb["xy"][None], axis=-1)
    errs = {}
    n = 0
    for q in np.flatnonzero(dd.min(1) <= 10.0):
        cand = rp["cand"][q]
        gd = np.linalg.norm(gb["xy"][cand] - ga["xy"][q], axis=1)
        idx = np.flatnonzero(gd <= 10.0)
        if not len(idx):
            continue
        kk = idx[np.argmin(gd[idx])]; c = int(cand[kk])
        relyaw = abs(np.degrees(np.angle(np.exp(1j * (gb["yaw"][c] - ga["yaw"][q])))))
        if (lab == "same") != (relyaw < 45):
            continue
        n += 1
        ref = ref_map(ga["xy"][q], ga["yaw"][q], gb["xy"][c], gb["yaw"][c], GRID)
        for name, P in readings(float(rp["rot_deg"][q, kk]), rp["shift_m"][q, kk], GRID).items():
            errs.setdefault(name, []).append(np.median(np.linalg.norm(P - ref, axis=1)))
    print(f"\n{A[4:9]}->{B[4:9]} {lab}: revisits with the true place in the registration's candidates: {n}")
    for name, v in sorted(errs.items(), key=lambda kv: np.median(kv[1])):
        print(f"   {name:24s} median over revisits of median point error: {np.median(v):7.2f} m   (p25 {np.percentile(v,25):.2f}  p75 {np.percentile(v,75):.2f})")
