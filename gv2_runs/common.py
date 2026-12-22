"""Shared harness: loads the two problems exactly as scripts/viewer/build_multi.py does and scores union ATE under one joint rigid SE(2) alignment."""

from __future__ import annotations
import importlib.util
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
NTU = Path("/home/wen/scratch4dr/regen/payload")
SNAIL = Path("/home/wen/scratch4dr/regen/snail_payload")
PRIORS = {"ntu": dict(rr=3e-4, sr=1e-3), "snail": dict(rr=1e-3, sr=3e-2)}


def _load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_fig = None


def fig():
    global _fig
    if _fig is None:
        _fig = _load(REPO / "experiments/phase6/figure_real_data.py", "figure_real_data")
    return _fig


def load(dataset):
    ee = fig().ee
    if dataset == "ntu":
        names, P, ref, edges, tkf, caches = ee.load_ntu(REPO, NTU)
    else:
        names, P, ref, edges, tkf, caches = ee.load_snail(SNAIL, REPO)
    Pb = ee.place_sessions([p.copy() for p in P], edges, min_support=ee.MIN_SUPPORT)
    Pb = Pb[0] if isinstance(Pb, tuple) else Pb
    pl_init = []
    for p0, pb in zip(P, Pb):  # identical to build_multi.py
        A = p0[:, :2] - p0[0, :2]
        B = pb[:, :2] - pb[0, :2]
        U, _, Vt = np.linalg.svd(A.T @ B)
        R2 = Vt.T @ U.T
        if np.linalg.det(R2) < 0:
            Vt[-1] *= -1
            R2 = Vt.T @ U.T
        dth = float(np.arctan2(R2[1, 0], R2[0, 0]))
        c, s = np.cos(dth), np.sin(dth)
        pl_init.append(
            (
                pb[0, 0] - (c * p0[0, 0] - s * p0[0, 1]),
                pb[0, 1] - (s * p0[0, 0] + c * p0[0, 1]),
                dth,
            )
        )
    E = [ee.Edge(e[0], e[1], e[2], e[3], e[4], *ee.INTER) for e in edges]
    return dict(
        names=names, P=P, ref=ref, Pb=Pb, E=E, tkf=tkf, pl_init=pl_init, ee=ee, dataset=dataset
    )


def hs_kwargs(D, spacing=50, scale_prior=0.3, rr=None, sr=None, **extra):
    d = D["dataset"]
    rr = PRIORS[d]["rr"] if rr is None else rr
    sr = PRIORS[d]["sr"] if sr is None else sr
    return dict(
        spacing=spacing,
        times=D["tkf"],
        placement_init=D["pl_init"],
        rate_prior=(rr,),
        scale_prior=(scale_prior,),
        scale_rate_prior=(sr,),
        **extra,
    )


def union_ate(D, poses, refs=None):
    ee = D["ee"]
    ref = np.concatenate(refs if refs is not None else D["ref"])
    X = np.concatenate([p[:, :2] for p in poses])
    R, t = ee.rigid2(X, ref)
    return float(np.sqrt(np.mean(np.sum((X @ R.T + t - ref) ** 2, axis=1))))


def per_session_ate(D, poses):
    ee = D["ee"]
    ref = np.concatenate(D["ref"])
    X = np.concatenate([p[:, :2] for p in poses])
    R, t = ee.rigid2(X, ref)
    return [
        float(np.sqrt(np.mean(np.sum((p[:, :2] @ R.T + t - r) ** 2, axis=1))))
        for p, r in zip(poses, D["ref"])
    ]


def meta(argv_extra=None, **priors):
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    import scipy

    return dict(
        git_sha=sha,
        dirty_tree=dirty,
        argv=sys.argv,
        priors_used=priors,
        datasets=dict(ntu_payload=str(NTU), snail_payload=str(SNAIL)),
        numpy=np.__version__,
        scipy=scipy.__version__,
        python=sys.version.split()[0],
        time=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )


def run_dir(exp):
    d = Path(__file__).resolve().parent / "runs" / exp / time.strftime("%Y%m%dT%H%M%S")
    d.mkdir(parents=True, exist_ok=False)
    return d
