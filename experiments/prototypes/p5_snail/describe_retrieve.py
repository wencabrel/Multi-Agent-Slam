"""Stage 2 of the SNAIL Phase 5 prototype: descriptors + retrieval. NO POSES.

Design: docs/design/p5_snail_prototype.md (ADR 0010). Reads only <out>/<role>/submaps.npz
(local-frame voxels). Never opens the ground-truth keyframe file or any reference trajectory;
tests/test_p5_prototype.py enforces that this source mentions neither.

usage: python -I experiments/prototypes/p5_snail/describe_retrieve.py --repo .
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def polar_descriptor(xyz, zmax, power, rings, sectors, rmax, zoff):
    """-> (G [rings, sectors] max height, P [rings, sectors] mean power, occ [rings, sectors] bool)."""
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    th = np.mod(np.arctan2(xyz[:, 1], xyz[:, 0]), 2 * np.pi)
    ok = r < rmax
    ri = np.minimum((r[ok] / rmax * rings).astype(int), rings - 1)
    si = np.minimum((th[ok] / (2 * np.pi) * sectors).astype(int), sectors - 1)
    flat = ri * sectors + si
    G = np.zeros(rings * sectors)
    np.maximum.at(G, flat, np.clip(zmax[ok] + zoff, 0.0, None))
    cnt = np.bincount(flat, minlength=rings * sectors)
    P = np.bincount(flat, weights=power[ok], minlength=rings * sectors) / np.maximum(cnt, 1)
    return G.reshape(rings, sectors), P.reshape(rings, sectors), (cnt > 0).reshape(rings, sectors)


def sc_distance(q, qocc, db, dbocc):
    """Scan-Context distance of one query [C, rings, sectors] to all db [N, C, rings, sectors].

    Columns = sectors; a column is used only if occupied in BOTH (as in our Eq. 11 rule).
    Distance = 1 - mean column cosine, minimised over all cyclic sector shifts of the query.
    -> (dist [N], best_shift [N])."""
    n, c, R, S = db.shape
    dbcol = db.reshape(n, c * R, S)
    dbn = np.linalg.norm(dbcol, axis=1)  # [N, S]
    dbo = dbocc.reshape(n, -1, S).any(axis=1)  # [N, S]: column occupied in any channel/ring
    qcol = qocc.reshape(-1, S).any(axis=0)  # [S]
    best = np.full(n, np.inf)
    arg = np.zeros(n, int)
    for s in range(S):
        qs = np.roll(q, s, axis=-1).reshape(c * R, S)
        qo = np.roll(qcol, s)
        qn = np.linalg.norm(qs, axis=0)
        dot = np.einsum("ks,nks->ns", qs, dbcol)
        both = dbo & qo[None, :] & (dbn > 0) & (qn[None, :] > 0)
        cos = np.where(both, dot / np.maximum(dbn * qn[None, :], 1e-12), 0.0)
        m = both.sum(1)
        d = np.where(m > 0, 1.0 - cos.sum(1) / np.maximum(m, 1), 1.0)
        better = d < best
        best[better] = d[better]
        arg[better] = s
    return best, arg


def load_descriptors(path: Path, dcfg: dict):
    with np.load(path, allow_pickle=False) as zf:  # read each array once (see describe_suite.load)
        z = {k: zf[k] for k in zf.files}
    off = z["offsets"]
    G, P, OCC = [], [], []
    for i in range(len(off) - 1):
        a, b = off[i], off[i + 1]
        g, p, o = polar_descriptor(
            z["xyz"][a:b],
            z["zmax"][a:b],
            z["power"][a:b],
            dcfg["rings"],
            dcfg["sectors"],
            dcfg["max_range_m"],
            dcfg["z_offset_m"],
        )
        G.append(g)
        P.append(p)
        OCC.append(o)
    return np.array(G), np.array(P), np.array(OCC)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("experiments/configs/p5_snail.yaml"))
    a = ap.parse_args()
    repo = a.repo.resolve()
    cfg = yaml.safe_load((repo / a.config).read_text())
    out = repo / cfg["out_dir"]
    desc = {
        r: load_descriptors(out / r / "submaps.npz", cfg["descriptor"]) for r in cfg["sessions"]
    }
    K = max(cfg["evaluation"]["recall_k"])
    summary = {}
    for qr, dr in cfg["evaluation"]["pairs"]:
        Gq, Pq, Oq = desc[qr]
        Gd, Pd, Od = desc[dr]
        res = {}
        for name, Q, D in (
            ("G", Gq[:, None], Gd[:, None]),
            ("GP", np.stack([Gq, Pq], 1), np.stack([Gd, Pd], 1)),
        ):
            dist = np.zeros((len(Q), len(D)))
            shift = np.zeros((len(Q), len(D)), int)
            for i in range(len(Q)):
                dist[i], shift[i] = sc_distance(Q[i], Oq[i][None], D, Od[:, None])
            res[f"{name}_dist"] = dist
            res[f"{name}_shift"] = shift
            res[f"{name}_topk"] = np.argsort(dist, axis=1)[:, :K]
        np.savez(out / f"retrieval_{qr}_to_{dr}.npz", **res)
        summary[f"{qr}->{dr}"] = dict(queries=len(Gq), database=len(Gd))
        print(f"{qr}->{dr}: {len(Gq)} queries x {len(Gd)} database", flush=True)
    (out / "retrieval_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
