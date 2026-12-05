"""Phase 7: does the in-repository chain (run_chain.sh) reproduce what the saved results were made from?

(1) every cache file of the regenerated work folder against the cache the saved results were produced with (--ref-cache-root: the folder holding superdr_ahrs/, superdr_gyrovel2/, fov_vel2/),
(2) every killer-demo result of the regenerated work folder (<work>/final/<pair>/killer_demo_*.json and *_maps.npz) against the saved one (outputs/phase7/final/<pair>/).
Numeric comparison, absolute tolerance TOL; a mismatch is listed with its key and the size of the difference.  The report is written to <work>/../results/chain_compare.txt.

usage (repo root): PYTHONPATH=. python experiments/phase7/regenerate/scripts/compare_chain.py --work outputs/phase7/regenerate/work --ref-cache-root <folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TOL = 1e-6


def cmp_value(a, b, path, bad):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                bad.append((f"{path}/{k}", "missing in one of the two"))
            else:
                cmp_value(a[k], b[k], f"{path}/{k}", bad)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            bad.append((path, f"length {len(a)} vs {len(b)}"))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                cmp_value(x, y, f"{path}[{i}]", bad)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (abs(a - b) <= TOL * max(1.0, abs(a), abs(b)) or (np.isnan(a) and np.isnan(b))):
            bad.append((path, f"{a} vs {b}"))
    elif a != b:
        bad.append((path, f"{str(a)[:60]} vs {str(b)[:60]}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--ref-cache-root", type=Path, required=True)
    ap.add_argument("--saved-final", type=Path, default=Path("outputs/phase7/final"))
    a = ap.parse_args()
    lines, n_bad = [], 0
    lines.append(f"(1) caches: {a.work} against {a.ref_cache_root}")
    pairs = [(a.work / "superdr_ahrs", a.ref_cache_root / "superdr_ahrs"), (a.work / "superdr_gyrovel2", a.ref_cache_root / "superdr_gyrovel2")]
    pairs += [(a.work / "fov_vel2" / s, a.ref_cache_root / "fov_vel2" / s) for s in ("library", "canteen")]
    for new, old in pairs:
        for f in sorted(old.glob("*.npz")):
            if not (new / f.name).exists():
                lines.append(f"   MISSING {new / f.name}")
                n_bad += 1
                continue
            z1, z2 = np.load(new / f.name), np.load(f)
            worst, bad_keys = 0.0, []
            for k in z2.files:
                if k not in z1.files:
                    bad_keys.append(f"{k}: missing")
                    continue
                x, y = np.asarray(z1[k], float), np.asarray(z2[k], float)
                if x.shape != y.shape:
                    bad_keys.append(f"{k}: shape {x.shape} vs {y.shape}")
                    continue
                d = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
                worst = max(worst, d)
                if d > TOL:
                    bad_keys.append(f"{k}: max |diff| {d:.3e}")
            n_bad += bool(bad_keys)
            lines.append(f"   {new.parent.name + '/' if new.parent.name == 'fov_vel2' else ''}{new.name}/{f.name:36s} max |diff| over keys {worst:.2e}  {'OK' if not bad_keys else 'MISMATCH ' + '; '.join(bad_keys)}")
    lines.append("")
    lines.append(f"(2) killer-demo results: {a.work / 'final'} against {a.saved_final}")
    for d in sorted((a.work / "final").glob("*")):
        for f in sorted(d.glob("killer_demo_*.json")):
            old = a.saved_final / d.name / f.name
            if not old.exists():
                lines.append(f"   {d.name}: no saved counterpart {old}")
                n_bad += 1
                continue
            bad = []
            cmp_value(json.loads(f.read_text()), json.loads(old.read_text()), "", bad)
            mp = f.with_name(f.stem + "_maps.npz")
            if mp.exists() and old.with_name(old.stem + "_maps.npz").exists():
                m1, m2 = np.load(mp), np.load(old.with_name(old.stem + "_maps.npz"))
                for k in m2.files:
                    x, y = np.asarray(m1[k], float), np.asarray(m2[k], float)
                    if x.shape != y.shape or (x.size and np.nanmax(np.abs(x - y)) > TOL):
                        bad.append((f"maps/{k}", f"shape {x.shape} vs {y.shape}" if x.shape != y.shape else f"max |diff| {np.nanmax(np.abs(x - y)):.3e}"))
            n_bad += bool(bad)
            lines.append(f"   {d.name:12s} {f.name}: {'IDENTICAL (tolerance %.0e)' % TOL if not bad else str(len(bad)) + ' DIFFERENCES'}")
            for k, v in bad[:12]:
                lines.append(f"        {k}: {v}")
    lines.append("")
    lines.append("RESULT: " + ("everything reproduced" if n_bad == 0 else f"{n_bad} item(s) differ"))
    out = a.work.parent / "results" / "chain_compare.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
