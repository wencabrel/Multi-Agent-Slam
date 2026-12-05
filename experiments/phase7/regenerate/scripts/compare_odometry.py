"""Phase 7: do the regenerated odometry versions (run_odometry.sh -> <work>/rio/rio_<seq>_<tag>.npz) reproduce the saved ones (outputs/phase65/rio_<seq>_<tag>.npz)?
Compared: the 4x4 poses (T) and the time stamps (t); a version passes when the largest absolute difference is below TOL.  ahrs_vel has no saved file under a fixed name and is not compared.
usage (repo root): PYTHONPATH=. python experiments/phase7/regenerate/scripts/compare_odometry.py --work outputs/phase7/regenerate/work --seq canteen_night ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TOL = 1e-6
TAGS = ["ahrs_free", "gyrobias_free", "gyrobias_vel", "gyrobias", "always", "ekf"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--saved", type=Path, default=Path("outputs/phase65"))
    a = ap.parse_args()
    lines, bad = [f"{'sequence':14s} " + " ".join(f"{t:>13s}" for t in TAGS)], 0
    for s in a.seq:
        row = []
        for t in TAGS:
            new, old = a.work / "rio" / f"rio_{s}_{t}.npz", a.saved / f"rio_{s}_{t}.npz"
            if not old.exists():                                         # no saved version under this name (e.g. the NTU sequences were only run in three versions)
                row.append(f"{'n/a':>13s}")
                continue
            if not new.exists():
                row.append(f"{'missing':>13s}")
                bad += 1
                continue
            z1, z2 = np.load(new), np.load(old)
            d = max(float(np.abs(z1["T"] - z2["T"]).max()) if z1["T"].shape == z2["T"].shape else np.inf, float(np.abs(z1["t"] - z2["t"]).max()) if z1["t"].shape == z2["t"].shape else np.inf)
            bad += d > TOL
            row.append(f"{d:13.1e}" if d <= TOL else f"{'DIFF ' + format(d, '.1e'):>13s}")
        lines.append(f"{s:14s} " + " ".join(row))
    lines.append("max |difference| of poses and time stamps; tolerance %.0e" % TOL)
    lines.append("RESULT: " + ("every compared version reproduced" if bad == 0 else f"{bad} version(s) differ or are missing"))
    out = a.work.parent / "results" / "odometry_compare.txt"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
